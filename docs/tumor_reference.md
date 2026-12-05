# Tumor catalog and treatment reference

Run the focused demo from the project checkout using its pinned Python 3.12 environment. The default port is 8511, and the reference uses `data/medical_reference/` unless you supply `--reference-dir`.

```powershell
python -B .\research_release\demo_v1\launch.py --reference-dir 'D:/Tumor_quantam_machine_learning/data/medical_reference'
```

Open the catalog from the MRI page. The existing launcher verifies and uses the frozen ResNet-50 and four-qubit PennyLane checkpoint. Supported slice labels are glioma, meningioma, pituitary and no tumor. The reference accepts a separate diagnosis confirmation for fictional cases. A user can follow an information link from an accepted MRI result. This link carries only the image-level label and leaves the clinical form empty. [Local catalog](http://127.0.0.1:8511/tumor-reference) · [Frozen model](mri_research_version.md)

## Import and provenance

The four supplied UTF-8 files are installed at `D:/Tumor_quantam_machine_learning/data/medical_reference/`. The copies match the supplied bytes. The importer accepts a UTF-8 BOM, reads files at startup and leaves originals intact. Restart after updating the inputs. The raw CSV copies are local artifacts and `clinical_rules.json` is tracked separately. [Importer and complete main-column list](../research_release/demo_v1/reference.py) · [Import verification](../output/medical_reference_import_20261203/import.json)

| File | Import contract |
|---|---|
| `brain_tumor_types_and_medicines.csv` | All 21 scenario columns listed in `SCENARIO_COLUMNS`. `scenario_id` must be unique. Paper IDs and URLs may both be blank when no paper is cited. `reviewed_on` uses an ISO date. |
| `brain_tumor_supportive_medicines.csv` | Requires unique `support_id` or `supportive_id` and `source_ids`. Original columns remain visible under supportive care. Add `research_paper_ids` if needed. |
| `brain_tumor_sources.csv` | Requires `source_id`, `title` or `source_title`, and `url` or `source_url`. |
| `brain_tumor_research_papers.csv` | Requires `paper_id` or `research_paper_id`, a `title`, `paper_title` or `research_paper_title`, and a `url`, `paper_url` or `research_paper_url`. |

IDs are case-sensitive. List multiple source or paper IDs with semicolons, whitespace, commas or vertical bars. Link IDs are resolved against the supplied registries and their URLs must use HTTPS. The interface shows the supplied evidence and regional approval text as attributed content. The research team must verify its authority, currency and applicability before authorizing a rule. Role, setting, diagnosis and biomarker text are preserved exactly. The search box browses the source text and has no role in eligibility matching.

The check found **65 scenarios, 3 supportive records, 69 sources and 19 paper summaries**. Headers, IDs and review dates passed validation. All **118 source links and 23 paper links** resolve, and the reverse indexes agree. Three general-context sources appear in the evidence index without scenario links. The URL fields agree with the linked registries. The audit checked the internal references and reviewed selected primary sources for the four provisional rules. It did not verify every linked publication or its clinical claims. [Import verification](../output/medical_reference_import_20261203/import.json)

## Configure reviewable rules

Place an optional `clinical_rules.json` beside the CSVs. Set `schema_version` to `1`. Define a `fields` object keyed by field ID and a `rules` array. Each field has a readable `label` and a `type` of `choice` or `age`. For choices, supply distinct exact `values`. The interface adds an `unknown` option. Set `not_applicable` as an allowed value when it is relevant to the field. An exact negative or not-applicable value is distinct from unknown. Ages are entered in months or years and compared in months with 12 months per year.

Each rule identifies `scenario_id`, `required_inputs`, `match`, `exclude`, `conflicts`, `missing_information`, `source_ids`, `reviewed_on`, `review_status` and `mode`. Match clauses are objects whose predicates must all hold. Choice predicates list allowed values. Age predicates use inclusive `min_months` and exclusive `max_months_exclusive` bounds; either side can be omitted. `exclude` and `conflicts` are arrays of clauses, each tested as a whole. List every referenced input in `required_inputs`. Missing findings prevent a match, and a detected conflict withholds the result. `review_status` can be `provisional` or `clinically_reviewed`; the latter records an independently documented review. `mode` is `reference`, `no_routine_systemic_medicine`, `research_only` or `disabled`. Use `research_only` explicitly for investigational records. Research-only roles and rules are excluded from ordinary matching.

Keep the CSV wording intact. If the reviewer can distinguish primary and alternative regimens, the rule can supply a `regimens` array. Each item has `name`, `relation` (`primary` or `alternative`) and ordered `phases`. A phase has `name` and `components`, a list describing a combination within that phase. The interface preserves this structure and displays all applicable scenarios without ranking medicines. Qualified review must establish the actual conditions and regimen structure from the primary evidence.

Without a rule, the scenario remains educational and is marked for specialist review. A malformed rule file disables matching until corrected. A missing or invalid CSV prevents importing the new catalog. The separately verified bundled fictional-case workflow remains available when the frozen app loads. The reference workflow has no database and keeps submitted fictional facts in memory for the request.

## Rule coverage for this import

The rule file pins all four CSV digests. Changing any input preserves browsing if the new CSVs validate and disables matching until the rules are reviewed against the new version. Four rules are provisionally enabled for fictional-case demonstrations. [Rule definitions](../data/medical_reference/clinical_rules.json)

| Scenario | Demonstrated behavior |
|---|---|
| P04 | Requires the confirmed diagnosis, pediatric age group, at least 12 months of age, the specific BRAF V600E alteration and clinician-assessed need for systemic therapy. The two components remain one combination. [FDA indication](https://www.fda.gov/drugs/cancer-approvals/fda-approves-dabrafenib-trametinib-pediatric-patients-low-grade-glioma-braf-v600e-mutation) |
| P05 | Uses the six-month minimum, the qualifying BRAF alterations and the relapsed or refractory setting. The demonstration also requires documented prior systemic therapy and progression, reflecting a narrower evidence scope than the U.S. indication. [FDA approval and trial population](https://www.fda.gov/drugs/cancer-approvals/fda-grants-accelerated-approval-tovorafenib-patients-relapsed-or-refractory-braf-altered-pediatric) |
| N01 | Reports the lack of a routine systemic option for the confirmed initial-management context. The result keeps the CSV's grade and local-management qualifications. [EANO guideline](https://doi.org/10.1093/neuonc/noab150) |
| N10 | Reports no routine systemic antitumor medicine for the confirmed nonfunctioning subtype when the required evaluations are documented. Hormone replacement stays a separate endocrine issue. [NCI treatment reference](https://www.cancer.gov/types/pituitary/treatment) |

**61 scenarios remain outside ordinary matching.** Six have explicit disabled rules (`AG01`, `AG06`, `AG10`, `AG13`, `N06`, `N19`), seven are presented under research-only or mixed evidence (`P06`, `P13`, `P21`, `N05`, `N13`, `N14`, `N16`), and 48 have no active rule. The catalog preserves applicable conditions and evidence for these records. It displays the AG01 treatment phases, N06 hormone-control alternatives and N19 separate regimens as educational references. These checks do not establish prescribing eligibility or qualified clinical validation. [AG01 trial](https://pubmed.ncbi.nlm.nih.gov/15758009/) · [N06 NIDDK reference](https://www.niddk.nih.gov/health-information/endocrine-diseases/prolactinoma) · [N19 guideline](https://pmc.ncbi.nlm.nih.gov/articles/PMC8917399/)

## Verify

```powershell
python -B -m pytest research_release/demo_v1/tests -q -p no:cacheprovider
python -B .\research_release\demo_v1\launch.py --verify-only
```

The fixture tests create synthetic records in the pytest temporary directory. The imported-record tests use the actual CSVs with fictional inputs. Browser verification uses the frozen model, a synthetic slice and the original imported evidence. [Software tests and browser evidence](../output/medical_reference_import_20261203/)
