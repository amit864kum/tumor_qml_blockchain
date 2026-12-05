# V01 — Independent public evaluation readiness

**3 December 2026. Readiness checks complete. Independent evaluation is deferred.** The workspace still has no qualifying public, patient-disjoint test cohort covering all four classes. Zero eligible test patients are verified for this project, and there is no public test membership lock. [D01 public-data review](d01_patient_linked_data_handoff.md) · [Readiness receipt](../output/v01_public_readiness_20261203/readiness_receipt.json)

## What was verified

| Item | Result |
|---|---|
| Frozen comparators | Both the classical `resnet50_M7_seed53` and the four-qubit hybrid `resnet50_M8_seed53` checkpoint digests match the archived selection record. These are the existing comparators. The R03 384 × 384 arm and the M02 margin candidate did not advance. |
| Archived input pipeline | Grayscale, aspect-preserving 224-pixel resize, centered black padding, three-channel conversion and fixed ImageNet normalization. Class indices are glioma 0, meningioma 1, pituitary 2 and no tumor 3. |
| Archived score policy | M8 applies temperature `0.6371225080051024` and acceptance threshold `0.6886108776539789` at slice level. Use raw highest-ranked classes for an initial common comparison. The M8 policy describes the deployed slice workflow. |
| Cohort linkage | The local BRISC manifest has 2,567 slice rows and zero populated patient IDs. The BDNeuro audit has 5,941 slice rows and no patient or study key. The public-source review has not established an eligible alternative. |
| Lock and metric software | All 54 Phase 4 synthetic tests passed. This verifies the rehearsal's linkage, lock and scoring controls on fixtures. |

The current `research_io.py` matches both the final release and input staging manifests. The older freeze document records a different loader digest. This readiness check pins the current released loader. [Final release manifest](../research_release/final_v1/release.json) · [Input staging manifest](../research_staging/mri_input_v1/frozen_sources.json) · [Synthetic test results](../output/v01_public_readiness_20261203/synthetic_lock_tests.xml)

## Public cohort decision on 3 December 2026

**NO-GO for independent scoring.** The additional public-source review verified zero eligible test patients. The review checked published metadata and a ZIP directory listing. Both frozen checkpoints, the score policy and seven other pinned files matched their recorded SHA-256 digests. No image payloads were downloaded, no test membership was locked and no training or scoring was performed. [Verification receipt](../output/v01_public_cohort_gate_20261203/evidence.json)

| Public release | Verified evidence and V01 decision |
|---|---|
| Siam and Khan, federated MRI v2 | The publisher reports four classes and a patient-wise split. The ZIP directory contains 10,417 JPEGs organized by client and class. It contains no separate patient or study mapping and no train, validation or test folders. The public evidence leaves patient grouping, development overlap and reference labels unverified. [Publisher release](https://data.mendeley.com/datasets/x69nzw9zzw/2) |
| Karim and Jerin, Dhaka MRI v1 | The description mentions four classes and integration with public benchmarks. The actual file listing has 159 JPEGs in `Tumor` and 1,262 in `No Tumor`, with no accompanying subtype, patient or provenance table. Published file hashes gave zero exact matches against 2,567 frozen BRISC rows and 5,941 BDNeuro audit rows. Re-exports and same-patient overlap remain unresolved, as does the control reference standard. [Publisher release](https://data.mendeley.com/datasets/h5gjxxfmrs/1) |
| Tlemcen-NeuroOncMRI v2 | The public README documents 45 patient-linked cases, with 28 primary tumor cases and 17 metastasis cases. The published cohort has no no-tumor control group and cannot meet the four-class protocol. [Publisher release](https://data.mendeley.com/datasets/9ns6748zkc/2) |

## What remains before scoring

1. Verify a public research release with the four reference classes, comparable acquisitions, clear reuse terms, and documented patient/study linkage and provenance. Confirm patient separation from development. [Public-data criteria](d01_patient_linked_data_handoff.md#public-data-criteria-for-reopening-v01)
2. Prespecify the evaluation unit and image selection or aggregation method. The archived classifier accepts individual slices. The Phase 4 runner accepts synthetic fixtures. A real public-data evaluation needs a separately verified input and scoring path. [Evaluation protocol](patient_level_evaluation_protocol.md#partition-and-freeze-procedure) · [Phase 4 implementation](phase4_patient_evaluation_implementation.md)
3. Bind the approved test membership, source, reference labels, eligibility and input rules, both checkpoint and preprocessing digests, policies, endpoints and analysis code into a real evaluation lock before scoring. Keep new tuning or calibration separate from test cases.

Report all-case accuracy, per-class precision and recall, macro F1, the confusion matrix, withholding and acceptance counts, accepted errors, and patient-aware intervals when suitable data support them. The current evidence supports the historical slice-level results. [Verified public research handoff](mri_public_research_handoff.md)
