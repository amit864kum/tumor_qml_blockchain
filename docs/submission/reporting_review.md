# Reporting and author review

Automated technical review dated 2026-11-20. This is an evidence crosswalk, not a clinical or institutional approval. The short topic labels below paraphrase the numbered [CLAIM 2024 checklist](https://rsna.github.io/claim/checklist.html). The canonical item wording and final page references must be checked by the authors.

| Item | Topic | Assessment | Repository evidence or gap |
|---|---|---|---|
| 1 | Technology | Yes | Title and abstract identify matched classical and simulated quantum learning |
| 2 | Abstract | Yes | Design, counts, primary effect, and limits stated |
| 3 | Context | Yes | Research-only matched comparison explained |
| 4 | Objectives | Yes | Primary and secondary contrasts fixed |
| 5 | Design timing | Partial | Retrospective public-image analysis; development decisions recorded |
| 6 | Goal | Yes | Head comparison rather than clinical deployment |
| 7 | Sources | Yes | BRISC provenance and release records |
| 8 | Eligibility | Yes | Audit ledgers, exclusions, training-only amendment |
| 9 | Processing | Yes | Resize, padding, normalization, mask rules |
| 10 | Subsets | Yes | Frozen manifest and scope decision |
| 11 | Anonymization | Partial | Publisher-anonymized files; original patient mapping unavailable |
| 12 | Missingness | Yes | Missing masks skipped; missing clinical fields disclosed |
| 13 | Acquisition | No | Complete scanner/sequence metadata unavailable |
| 14 | Reference labels | Partial | Publisher labels used; no independent pathology confirmation |
| 15 | Label rationale | Partial | Four-category benchmark is explicit; diagnostic validity limited |
| 16 | Annotators | No | Qualified reviewer identities and expertise not verified |
| 17 | Test annotation | Partial | Publisher classes retained; no independent adjudication |
| 18 | Rater variability | No | No expert repeat-annotation study |
| 19 | Assignment | Yes | Group-aware split and immutable partitions |
| 20 | Separation | Partial | Recorded groups checked; patient separation unverified |
| 21 | Sample size | Partial | Available cohort counts reported; no prospective power calculation |
| 22 | Architecture | Yes | Backbone, pooling, bottleneck, heads specified |
| 23 | Software | Yes | Versioned environment and dependency freeze |
| 24 | Initialization | Yes | ImageNet version, seeded head/circuit initialization |
| 25 | Optimization | Yes | Losses, rates, stopping rule, recovery procedure |
| 26 | Selection | Yes | Validation-only checkpoint selection, all seeds retained |
| 27 | Ensembles | NA | Separate runs reported; no ensemble |
| 28 | Metrics | Yes | Saved probabilities support class, calibration, and risk metrics |
| 29 | Uncertainty | Partial | Group bootstrap reported; patient-level inference unavailable |
| 30 | Sensitivity | Yes | Four frozen stressors; post-study circuit diagnostics separately labeled |
| 31 | Interpretability | Partial | Attention alignment/deletion extension; no causal-fidelity claim |
| 32 | Internal test | Yes | All 33 frozen evaluations verified |
| 33 | External test | Partial | All nine frozen models tested on 221 screened images; patient/source independence remains unverified |
| 34 | Trial registry | NA | No clinical trial or prospective intervention |
| 35 | Cohort counts | Partial | Image counts available; patient/examination counts unknown |
| 36 | Clinical profile | No | Age, sex, clinical status, and pathology unavailable |
| 37 | Performance | Yes | Every seed and paired interval retained |
| 38 | Diagnostic precision | Partial | Image-category class metrics; no patient-level diagnostic claim |
| 39 | Failures | Partial | Pituitary misses documented; broader clinical failure review absent |
| 40 | Limitations | Yes | Patient identity, annotation quality, class counts, scope, simulator limits |
| 41 | Clinical role | Yes | Research education only; no deployment or prescription |
| 42 | Protocol | Yes | Configuration, manifests, selection and scope records linked |
| 43 | Availability | Partial | Local artifacts exist; a public release URL and redistribution review are pending |
| 44 | Support | No | Authors have not supplied funding/support declarations |

## Scientific conclusions

The negative matched head result is supported by the frozen data. No evidence establishes a quantum advantage, clinical validity, patient-level independence, or fully independent external patients. Expanded factorial runs and post-study diagnostics must not be presented as prospective confirmation on the already inspected internal test.

## Information reserved for the authors

The user could not supply author details. The draft is therefore anonymized. Authorship and affiliations, contributions, funding, conflicts, institutional requirements, data-redistribution permission, venue choice, submission rules, and applicable AI-assistance disclosure remain unresolved. None is replaced with an invented declaration. No external submission is authorized by preparing these files.

The [clinical review worksheets](../../data/clinical_review_packet/README.md) are ready for a qualified reviewer, with no decisions prefilled. The file-based patient-provenance investigation is closed with its independence limitation retained. The [venue preparation note](venue_requirements.md) records verified candidate deadlines and formatting gaps; the current generic PDF is not a venue-approved submission.

## Build and venue check

Use the source generated by `python experiments/build_paper_package.py`, then compile `docs/submission/paper.tex` with Tectonic. The [IEEE template guidance](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/) supports the generic conference layout. Page limits, anonymous-review rules, deadlines, fees, copyright text, and PDF validation are venue-specific and remain pending selection.
