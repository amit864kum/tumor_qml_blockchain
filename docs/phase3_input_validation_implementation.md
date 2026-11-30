# Phase 3 MRI input validation

**Build `mri-input-staging-v1`** · November 29, 2026 · **RESEARCH ONLY — NOT FOR CLINICAL DIAGNOSIS**

The audit reproduced an accepted 87.99% pituitary score when the frozen app received a blank black PNG. In staging v1 that input stops before classifier or segmenter execution. The verified launcher and original application remain a separate reproducible release. [Readiness finding](clinical_validation_readiness_audit.md#verified-academic-implementation-and-open-defects)

## Start and verify the separate build

Use the same pinned Windows CPU study environment. The new launcher works from any directory when invoked by absolute path. The default address is `http://127.0.0.1:8506/`. It serves loopback only. [Pinned environment](../output/mri_final_working/reproducibility/runtime-win-cpu.txt)

```powershell
python 'D:/Tumor_quantam_machine_learning/experiments/launch_mri_input_staging_v1.py' --verify-only
python 'D:/Tumor_quantam_machine_learning/experiments/launch_mri_input_staging_v1.py'
```

For baseline replay, use `experiments/launch_research_app_20261128.py` and its existing default port 8503. Do not substitute staging v1 for a frozen reproduction that expects unrestricted historical input behavior. A future migration should compare supported inputs, review all guard rejections and approve a source-specific regression record before changing the default entry point. [Canonical reproduction](phase1_reproduction.md) · [Regression evidence](phase3_regression_and_integrity_report.md)

## Validation rules and basis

| Check | Rule and evidence |
|---|---|
| Transport and container | The existing 8 MiB, 16,777,216-pixel and one-frame caps remain. Required length is checked before reading the body. JPEG and PNG must have matching signatures and clean terminators. The PNG decoder verifies checksums and both formats must fully decode with truncation tolerance disabled. Unexpected trailing bytes are outside this staging contract. Every one of the 2,184 BRISC development JPEGs ended with JPEG EOI. Pixel and edge limits bound decode size. They do not qualify the deployment for arbitrary production load. |
| Size and aspect | Raster edges must be 16–4,096 source pixels. The minimum reuses the existing panel-edge bound. A single slice or crop must retain at least 16 pixels on the short edge after the frozen 224-pixel resize. Thinner results need review. Development short edges were 174–1,365 pixels, the largest edge was 1,427, and the largest aspect ratio was 1.973. The new limits are supported raster bounds, not MRI protocol or resolution requirements. |
| Uniform and nearly uniform content | Exact constant pixels stop. So do native grayscale span ≤4 on the 0–255 scale or ≥99.99% of pixels in any three adjacent levels. The first rule covers very small intensity range and the second covers nearly blank fields with isolated bright/dark artifacts. The observed development minimum native span was 181 and the largest concentration in any three levels was 74.63%. These guardrails target extreme cases and were assessed with synthetic controls and development files. They are unvalidated for other scanners, protocols and export methods. |
| Resized content and preprocessing | Use the frozen aspect-preserving `prepare_slice` transform. Verify float32 tensor shape `(3, 224, 224)`, finite values and a meaningful content rectangle. Review a content rectangle whose recovered grayscale span is ≤4 after resizing. This excludes padding from the measurement. A checkerboard that lost its contrast in the resize exercised this path. The actual inference call compares its tensor exactly against the qualified tensor before invoking the model. |
| Transparency and montage | Visible transparency requires an opaque original export for local review. The frozen grid heuristic still diverts recognizable montages from single-slice inference. Review and extraction use the original source hash, manual box confirmation in the browser, and validated original coordinates. Each crop must qualify separately. A rejected panel returns only its bounds and structured error, leaving siblings available. |

All model-bearing requests use `/predict`. A browser batch sends separate requests to that endpoint. A reviewed montage submits only crops that passed extraction validation, and `/predict` checks each of those bytes again. Inspection, extraction, and the separate education route do not invoke the classifier. A request sent directly to `/predict` follows the same guard as the browser. There is no staged `/predict-batch` endpoint. [Serving code](../research_staging/mri_input_v1/server.py) · [Browser workflow reused from the frozen build](../output/mri_final_working/src/tfbi_hqml/mri_workflow.js)

### API outcome contract

| State | Behavior |
|---|---|
| `INPUT_REJECTED` | Request-level validation error with `state`, `error_code` and user-readable `error`. For an invalid crop, the same fields appear on that crop in the extraction response, with its original bounds. No scores, label, acceptance, outline or treatment action. |
| `INPUT_REVIEW_REQUIRED` | No prediction until the user reviews and supplies a supported image. Used for observable problems such as extreme aspect, transparency, unusable transformation and lost detail. It is distinct from classifier abstention. |
| Qualifies for scoring | The unchanged seed-53 model and validation-derived cutoff run with the frozen class order and transform. Staging withholds the experimental outline on classifier abstention and leaves quantitative area disabled. Education remains a separate manual attestation workflow. |

## Limits and remaining risks

- A passing image can be extreme noise, a clipped or blurred pattern, unfamiliar anatomy, a non-MRI raster, or an unrecognized montage. Staging v1 has no validated modality, sequence, scan-quality or out-of-distribution detector. It has no test of whether tissue or diagnostic information is present. Large legitimate black backgrounds and low contrast are insufficient by themselves to reject an image. [Control results](phase3_input_validation_test_results.md)
- JPEG/PNG exports provide no verified acquisition metadata, study identity or patient-level grouping. Reliable imaging suitability or OOD criteria would need a prospectively specified input contract, scanner and sequence metadata, qualified quality labels for relevant failures and varied unsupported inputs, plus development and locked site- and patient-disjoint evaluation. A modality or OOD model would be a separate research experiment. [Patient-level protocol](patient_level_evaluation_protocol.md)
- Local controls bound per-file input. Authenticated access, policy-governed hosting, protected audit logging, medical imaging de-identification, operational limits/monitoring and clinical validation are open. [Phase 4 plan](phase4_research_staging_implementation_plan.md)

## Files added

- [Launcher](../experiments/launch_mri_input_staging_v1.py) and [shared-source lock](../research_staging/mri_input_v1/frozen_sources.json) pin the baseline assets and staging origins.
- [Input checks](../research_staging/mri_input_v1/input_quality.py) and [staging server](../research_staging/mri_input_v1/server.py) implement the gate and the staged route contract. The browser uses the frozen HTML and JS with a staging notice added to the served page.
- [Synthetic fixtures](../research_staging/mri_input_v1/fixtures.py), [Python regressions](../research_staging/mri_input_v1/tests/test_input_quality.py), [browser regression](../research_staging/mri_input_v1/tests/verify_staging_browser.cjs), [browser runner](../research_staging/mri_input_v1/tests/run_browser_checks.ps1), [development audit runner](../experiments/audit_mri_input_staging_v1.py), and [integrity runner](../experiments/verify_mri_input_staging_integrity.py) reproduce the evidence.
- [Test results](phase3_input_validation_test_results.md), [regression and integrity report](phase3_regression_and_integrity_report.md), and [Phase 4 plan](phase4_research_staging_implementation_plan.md) accompany this implementation report. Local outputs are generated under `output/phase3_mri_input`.
