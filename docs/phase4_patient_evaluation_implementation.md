# Phase 4 offline patient evaluation implementation

**Build `patient-eval-v1`** · November 29, 2026 · **RESEARCH ONLY — SYNTHETIC DATA — NOT CLINICAL VALIDATION**

This separate, standard-library Python tool rehearses patient linkage, adjudication, locking and paired evaluation. It accepts artificial text fixtures and programmed probabilities. It has no network listener, real MRI intake, model inference, or training path. The application, frozen classifier, and medicine-information workflow remain separate. [Phase 3 baseline](phase3_input_validation_implementation.md) · [Synthetic results](phase4_synthetic_validation_results.md)

## Components and evidence

| Component | Implementation | Verification |
|---|---|---|
| Versioned manifest | `patient-manifest/1` defines pseudonymous patient and custodian linkage records, studies/exams, optional series acquisition context, image or volume identity, file reference and SHA-256, eligibility and four partitions. The portable schema defines shape. The Python validator applies relationship and byte-level rules. | [Portable schema](../research_staging/patient_eval_v1/manifest-v1.schema.json) · [Validator](../research_staging/patient_eval_v1/manifest.py) · [Tests](../research_staging/patient_eval_v1/tests/test_manifest_and_review.py) |
| Identity separation | A supplied canonical pseudonym groups aliases and repeat studies. Partition is inherited from patient to study, series and image. Missing or ambiguous linkage, reuse of a linkage record for a different canonical identity, duplicate keys, conflicting parents and exact duplicates crossing partitions all stop the run. Same-patient re-exports may be retained as exclusions only when at most one is eligible. | [Synthetic inventory](../output/phase4_patient_evaluation/validation.json) · [Leakage regressions](../research_staging/patient_eval_v1/tests/test_manifest_and_review.py) |
| Evidence and adjudication | `clinical-reference/1` stores separately versioned study/image references. The queue omits diagnoses and predictions. The `adjudication-ledger/1` records independent reader events, source/evidence references, supersession, separate adjudicator, basis, UTC time and decision. A revised reader decision reopens the resolution. A specialist-adjudicated label must match the current recorded outcome. | [Code](../research_staging/patient_eval_v1/adjudication.py) · [Synthetic restricted review report](../output/phase4_patient_evaluation/bundle/restricted/locked_test/review_report.json) |
| Freeze and permission boundary | `propose` binds exact sorted test membership, raw manifest and reference/ledger hashes, file-backed mock checkpoint hashes, source checksum, preprocessing/calibration/policy versions, unit, eligibility, metrics and bootstrap settings. `seal` consumes a separate approval record for that exact proposal and writes one canonical lock per bundle. Evaluation checks all bindings before reading prediction bytes. | [Locking](../research_staging/patient_eval_v1/locking.py) · [Sealed synthetic lock](../output/phase4_patient_evaluation/bundle/restricted/locked_test/lock.json) · [Drift and authorization tests](../research_staging/patient_eval_v1/tests/test_lock_and_metrics.py) |
| Evaluation | Both arms must supply one keyed row for each identical eligible input, including explicit unavailable outputs. Labels and outputs join only during custody-side evaluation. Model identity, input digests, policy versions, approval and generation/execution order are checked. Exported results include counts, patient-clustered intervals and execution/source/input provenance. | [Metrics](../research_staging/patient_eval_v1/metrics.py) · [Synthetic results](../output/phase4_patient_evaluation/synthetic_results.json) · [Hand-checked metrics](../research_staging/patient_eval_v1/tests/test_lock_and_metrics.py) |
| Privacy and controlled errors | Fixed enumerations and synthetic ID formats, strict schemas, duplicate JSON-key rejection, bounded reads, expected paths beneath the bundle, noncanonical path rejection and ASCII text-fixture sentinels. Writes create new artifacts exclusively. Errors report a code and schema location. Aggregate metric output records digests and counts, with no raw files, paths, names or dates of birth. | [I/O and validation](../research_staging/patient_eval_v1/schema.py) · [CLI](../research_staging/patient_eval_v1/__main__.py) · [Synthetic fixtures](../research_staging/patient_eval_v1/fixtures.py) |

## Reference and partition rules

The four research labels are glioma, meningioma, pituitary tumor and no tumor. Supported evidence states include confirmed clinical, specialist-adjudicated, provisional report-derived, unverified dataset label, unknown and disputed. In this build all evidence records and roles are simulated. An eligible positive slice needs its own visible-tumor reference evidence and a matching verified study label. A negative control needs a supported negative full-exam record and separate slice review. An unknown study label or lack of visible tumor on a slice from a positive study cannot create a no-tumor control. Unverified, unresolved or missing references block eligibility. Out-of-scope and disputed fixtures are retained as exclusions with reasons. [Binding checks](../research_staging/patient_eval_v1/adjudication.py)

Training and validation consume `export --purpose development`. Calibration consumes `export --purpose calibration`. These routes read only their own references and verify bytes only within their allowed partitions. Locked-test outcomes are stored under `restricted/locked_test`; routine exports do not open that custody tree or its test inputs and cannot select a locked-test purpose. `review-report` is a separate, explicit custody action. This is controlled software routing in a synthetic local bundle. A user with filesystem access can still open or copy the files. Real data require separately enforced storage and roles, protected releases and authenticated custody. [Export boundary test](../research_staging/patient_eval_v1/tests/test_manifest_and_review.py)

## Run the synthetic rehearsal

From the repository root, use Python 3.11 or newer. Use a fresh evidence directory and run commands in order. The configured mock 0.65 cutoff has no connection to the deployed 0.6886108776539789 cutoff.

```powershell
$out = 'output/phase4_patient_evaluation_recheck'
$bundle = "$out/bundle"
$private = "$bundle/restricted/locked_test"
python -B -m research_staging.patient_eval_v1 make-fixtures --bundle $bundle
python -B -m research_staging.patient_eval_v1 validate --bundle $bundle
python -B -m research_staging.patient_eval_v1 export --bundle $bundle --purpose development --output "$out/development.json"
python -B -m research_staging.patient_eval_v1 export --bundle $bundle --purpose calibration --output "$out/calibration.json"
python -B -m research_staging.patient_eval_v1 review-queue --bundle $bundle --group locked_test --output "$private/review_queue.json"
python -B -m research_staging.patient_eval_v1 review-report --bundle $bundle --group locked_test --output "$private/review_report.json"
python -B -m research_staging.patient_eval_v1 propose --bundle $bundle --output "$private/proposal.json"
python -B -m research_staging.patient_eval_v1 fixture-authorization --proposal "$private/proposal.json" --output "$private/authorization.json"
python -B -m research_staging.patient_eval_v1 seal --bundle $bundle --proposal "$private/proposal.json" --authorization "$private/authorization.json"
python -B -m research_staging.patient_eval_v1 fixture-predictions --bundle $bundle --output "$private/predictions.json"
python -B -m research_staging.patient_eval_v1 evaluate --bundle $bundle --output "$out/results.json"
python -B -m pytest -q -ra -p no:cacheprovider --basetemp tmp/phase4_patient_eval/recheck research_staging/patient_eval_v1/tests
```

### Manual approval and documented changes

The rehearsal uses the explicit `synthetic_fixture` approval mode. A manual synthetic rehearsal instead obtains an approval file from the designated research custodian after reviewing the proposal. The required fields are `schema: evaluation-authorization/1`, `scope: synthetic_only`, `decision: approved`, `approval_mode: recorded_human_research`, the protocol’s pseudonymous `actor_id`, a distinct synthetic `approval_id`, UTC `timestamp`, and `proposal_sha256`. Use the SHA-256 of the unedited CLI-generated proposal, such as `(Get-FileHash -Algorithm SHA256 "$private/proposal.json").Hash.ToLowerInvariant()`. `seal` never manufactures the approval. This record checks scope and binding. It does not authenticate the person, verify credentials, or substitute for institutional authorization.

To amend a lock, retain the previous lock and generate a separate bundle with a new `--dataset-version`, then pass `--prior-lock`, `--change-ref` and `--reason` to both `propose` and `seal`. The reasons are `revised_eligibility`, `corrected_linkage`, `corrected_reference` and `updated_protocol`. Obtain an approval for the new proposal. In a future real study, test-informed changes after unblinding require a fresh independent confirmatory cohort under a reviewed plan. [Amendment tests](../research_staging/patient_eval_v1/tests/test_lock_and_metrics.py)

## Remaining limits

The code can verify the internal consistency of a supplied linkage record. It cannot establish who the source patient was, validate a credential or resolve an unknown cross-site identity. Exact byte checks supplement linkage only. There is no near-duplicate algorithm in this build. If added, its matches should remain review flags until a custodian confirms the linkage. A separately justified and validated study-level aggregation method is absent, so the runner refuses unsupported analysis units and locked volume inputs and reports **patient-grouped slice metrics** only. [Real-data requirements](phase5_remaining_clinical_validation_blockers.md)
