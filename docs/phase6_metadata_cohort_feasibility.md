# Phase 6 MR-RATE metadata cohort feasibility

**November 29, 2026.** Public documentation was reviewed and the metadata auditor was exercised with generated CSVs. No restricted MR-RATE files, reports or scans were acquired or analyzed.

## Evidence before access

The provider describes 83,425 unique patients, 98,334 studies and 705,254 volumes across brain and spine. These are release-wide counts. The technical guide documents 37 binary report-derived pathology columns, and the contrastive pretraining documentation describes 32 categories and 97,896 labeled studies. The public taxonomy includes the three names below. The project needs the actual authorized header, pinned release, coverage and class counts before drawing cohort conclusions. [Dataset card](https://huggingface.co/datasets/Forithmus/MR-RATE) · [Data guide](https://github.com/forithmus/MR-RATE/blob/main/data-preprocessing/docs/dataset_guide.md) · [Pretraining label notes](https://github.com/forithmus/MR-RATE/blob/main/contrastive-pretraining/README.md#pathology-categories) · [Public taxonomy](https://github.com/forithmus/MR-RATE/blob/main/contrastive-pretraining/data/pathologies.json)

| Category | Raw MR-RATE patients and studies | Clinically eligible real patients and studies verified here | Reference and remaining evidence |
|---|---|---|---|
| Glioma | Unknown / unknown | 0 verified / 0 verified | Public schema documents a provisional study-level report flag. Validate against the approved clinical reference hierarchy and document subtype and index exam. |
| Intracranial meningioma | Unknown / unknown | 0 verified / 0 verified | Provisional report flag. Seek pathology or a prespecified specialist imaging and follow-up standard for appropriate cases. |
| Pituitary adenoma | Unknown / unknown | 0 verified / 0 verified | Provisional report flag specific to adenoma. A specialist must define the mapping between eligible adenomas/PitNETs and the project's broader pituitary tumor category, and document endocrine, imaging or pathology evidence as applicable. |
| Clinically verified no tumor | Unknown / unknown | 0 verified / 0 verified | No verified negative cohort was obtained. Establish the reference on complete, adequately covered, clinically referred brain exams and approved follow-up where indicated. |

Zero verified means the project has confirmed no qualifying individuals. Actual cohort availability is unknown. The three positive-category counts may overlap at patient level even if studies with multiple positive flags are removed.

| Feasibility dimension | What the evidence supports | What remains open |
|---|---|---|
| Linkage and provenance | Public schema documents `patient_uid` for grouping and `study_uid` plus study-scoped `series_id` for joins. Provider describes patient-based train, validation and test assignments. | Actual key consistency, missingness, cross-split uniqueness and source overlap are unverified. An identity attestation from the custodian is necessary for claims beyond the supplied linkage namespace. |
| Compatible acquisition | Documented sequences include T1w, T2w, FLAIR, SWI and MRA. The provisional screen requires at least one explicitly documented brain post-contrast T1 series in axial, coronal or sagittal plane. | Publisher guide reports no confirmed contrast label in the documented series table and its card lists series-level body-part labels as forthcoming. `SeriesNumber` measures order. Age, pre-treatment status, series coverage, quality and possible sellar protocol confounding need separate review. |
| Reference quality and slice visibility | Published labels describe reports at study level. A study flag can prioritize a record for later review. | No approved clinical reference table or slice visibility labels were obtained. A qualified team needs to review full exams, eligibility and diagnosis, adjudicate disagreement, and assess lesion visibility separately if a slice-based design is chosen. |
| Access and permitted use | Public documentation is readable. Restricted files require the provider's gated access process and noncommercial scope. Attribution, confidentiality and redistribution terms apply. | Project approval, ethics determination, permission for an exact extract, accepted terms, workspace authorization and disclosure rules remain pending. A later image evaluation needs separate scope approval. |

Source notes and the approved reference design are in the [data guide](https://github.com/forithmus/MR-RATE/blob/main/data-preprocessing/docs/dataset_guide.md), [access terms](https://huggingface.co/datasets/Forithmus/MR-RATE) and [patient-level protocol](patient_level_evaluation_protocol.md).

## Auditor and input contract

**Version `mrrate-metadata/1`.** The offline command shares Phase 4 partition names, safe errors and write-once output. It maps publisher `train`, `validation` (or `val`), and `test` to `training`, `validation`, and `locked_test` for protection. This mapping leaves publisher test membership untouched and implies no project lock or independent clinical cohort. The existing Phase 4 evaluator accepts synthetic manifests only. This auditor writes aggregate feasibility JSON and creates no image manifest, clinical adjudication record, patient-level outcome or Phase 4 lock. [Auditor entry point](../research_staging/mrrate_metadata_v1/__main__.py) · [Audit implementation](../research_staging/mrrate_metadata_v1/audit.py) · [Phase 4 contract](../research_staging/patient_eval_v1/manifest-v1.schema.json)

| Input | Required fields used |
|---|---|
| `--splits` | `study_uid`, `patient_uid`, `split`. Supply the approved linkage index across the relevant partitions to detect repeat patients and crossings. |
| `--labels` | `study_uid`, `Glioma`, `Intracranial meningioma`, `Pituitary adenoma`, with exact `0`/`1` flags. Other pathology flags are outside this screen. |
| `--series`, repeatable | `study_uid`, `patient_uid`, `series_id`, `classified_modality`, `acquisition_plane`. Use approved development-only extracts of the released series tables. `SeriesNumber` is ignored. |
| `--series-evidence`, optional | Custodian-verified companion table with `study_uid`, `series_id`, `body_part` (`brain`, `spine`, `other`, `unknown`), `contrast_status` (`post_contrast`, `noncontrast`, `unknown`), and `site_code` (blank or a custodian-approved `SITE-` code). These are companion fields, distinct from the vendor CSV. Unknown or missing fields cannot qualify a series. |
| `--exclusions`, optional | Custodian-approved vetoes with `study_uid`, `reason` (`ambiguous_reference`, `disputed_reference`, `unsupported_reference`). A joined veto excludes the study even when the reason is blank or unsupported. |

Use UTF-8 CSV (optional BOM). Minimize fields before transfer. Keep free-text reports, exact dates, identifiers outside the approved linkage scope, access credentials, and image paths out of the extracts. All label, series, evidence and veto inputs must be development-only. The auditor rejects rows tied to the publisher test studies listed in the split index. It quarantines all development studies of any patient key appearing in multiple partitions. Custodian separation remains essential because software can only check supplied keys.

The output reports invalid identifiers, duplicates on audited fields, conflicting keys, missing joins and patient partition crossings. The mutually exclusive study flow uses the valid study keys in the split table as its denominator. Invalid study-key rows are counted separately. Raw linked positives count all valid target flags in linkable development studies, including co-occurrences and studies that fail later gates. Sequence and plane summaries count deduplicated series with valid owners and nonconflicting series evidence. Metadata-compatible counts require one target flag, no review veto, verified acquisition fields, and consistent linkage. They remain provisional. All three flags equal to zero, incomplete labels, and competing or disputed records supply no verified negative controls. The auditor cannot set clinical eligibility or infer slice-level tumor visibility.

Coded site counts are produced only for compatible cases whose qualifying series agree on one trusted code. The entire coded breakdown is suppressed if any returned site cell has fewer than five unique patients. That is a conservative local default for this output, separate from sample-size planning. It does not authorize disclosure. Apply the approved disclosure rules to all aggregate outputs, including differences across reports.

## Reproduction and approved intake

Run the generated synthetic CSV tests from the project root using the existing Python environment with pytest installed.

```powershell
python -m pytest research_staging/mrrate_metadata_v1/tests -q
```

Only after the checklist is closed and the user explicitly confirms authorization, run the following in the approved workspace. The paths below are examples for a future approved extract. They do not point to current project data.

```powershell
python -m research_staging.mrrate_metadata_v1 --scope approved_metadata --confirm-authorized-access --authorization approved-scope.json --splits splits.csv --labels development-labels.csv --series development-series.csv --series-evidence development-series-evidence.csv --output site-private-feasibility.json
```

The institution or authorized requester supplies a private JSON record containing `schema` (`mrrate-metadata/1`), `scope` (`approved_metadata`), `release_revision` (full 40-character lowercase Git commit from the dataset release), `approvals` and `files_sha256`. The six required approval fields are `supervisor_authorized`, `ethics_determination_recorded`, `metadata_use_authorized`, `terms_accepted`, `workspace_authorized` and `noncommercial_purpose_agreed`. Each records a documented affirmative permission or applicable favorable determination. Include lowercase SHA-256 values for the supplied files, with keys `splits`, `labels`, `series_1` and subsequent numbered series arguments in invocation order, plus `series_evidence` or `exclusions` when supplied. No signed institutional records, personal names or passwords are required by the CLI. The confirmation flag and file binding help prevent accidental ingestion. They cannot authenticate the reviewer or replace authorization. The current build has only been verified against synthetic files.

## Inputs needed for statistical sizing

The statistician and clinical sponsor need the intended population and study unit, target class prevalences and eligible patient counts by site, index-exam retention and uncertain-reference rates, prespecified clinical endpoints and acceptable precision or error bounds, and expected accepted coverage and paired model disagreement. Account for class imbalance, site clustering, subgroup precision, repeated exams and any planned exclusions before selecting a design. The Phase 6 audit sets no enrollment target. [Statistical plan](patient_level_evaluation_protocol.md#sample-size-and-analysis-plan)
