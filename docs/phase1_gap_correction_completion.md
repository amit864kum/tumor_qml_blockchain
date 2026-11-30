# Phase 1 gap correction completion report

The versioned launcher, opt-in future loss aggregation, and author-review manuscript revision are complete. The installed seed-53 classifier, its policy and data splits, the archive, the existing manuscript and the historical results match the recorded hashes. No classifier was retrained and no historical prediction was edited.

## Verification

| Check | Passed | Failed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Complete verified working application suite | 144 | 0 | 0 | [Log](../output/phase1_gap_corrections/phase1_working_suite.log) |
| Complete root source suite | 123 | 0 | 0 | [Log](../output/phase1_gap_corrections/phase1_root_suite.log) |
| Targeted source-version tests | 2 | 0 | 0 | [Combined targeted log](../output/phase1_gap_corrections/phase1_targeted.log) |
| Targeted loss arithmetic and isolation tests | 3 | 0 | 0 | [Combined targeted log](../output/phase1_gap_corrections/phase1_targeted.log) |
| Chrome single-image, batch and montage scenario | 1 | 0 | 0 | [Workflow evidence](../output/phase1_gap_corrections/workflow_browser.json) |
| Chrome educational-information scenario | 1 | 0 | 0 | [Medicine evidence](../output/phase1_gap_corrections/medicine_browser.json) |

The suites overlap, and the root total includes the five targeted tests. Chrome exercised all eight reviewed montage panels, three valid batch items, one invalid batch item, and individual-versus-batch/panel parity. Prediction workflows did not issue medicine lookups. The education test covered five diagnoses, eight denied API scenarios, and reset of confirmation. The versioned launcher started from the project `tmp` directory with the older source present in `PYTHONPATH`. The status endpoint reported the pinned working module path, `resnet50_M8_seed53`, the frozen policy and both SHA-256 values. [Runtime status](../output/phase1_gap_corrections/startup.json)

The archive and prior author-review files retain their recorded hashes. Reconstructed accuracy, balanced accuracy, macro F1, confusion and the fixed-policy counts from 12 checksum-verified historical prediction sets. All matched the independently audited records. Software checks and numerical parity establish behavior on the tested cases. Historical classifier accuracy and its limitations remain separate. [Metric reconstruction and integrity evidence](../output/phase1_gap_corrections/historical_metric_reconstruction.json)

The 10-page manuscript revision preserves the previous text, four tables, three figures and references, adding five evidence-supported paragraphs. It now states recorded group and hash separation, missing patient linkage, historical external scope, **56 errors among 200 accepted screened BDNeuro predictions**, limitations of score scaling under shift, the active trained circuit and its attribution limits, post hoc analysis timing, historical loss aggregation, educational scope and withheld numeric tumor area. It retains the existing BRISC and BDNeuro class distributions, meningioma recall, pituitary precision, exclusion flow and stronger classical comparison. The bundled renderer could not start because LibreOffice was absent. Microsoft Word exported the PDF and all ten pages were inspected. The revision remains in author-review format. [Revised DOCX](../output/publication/Tumor_Detection_Research_Manuscript_Phase1_Author_Review.docx) · [Reviewed PDF](../output/pdf/Tumor_Detection_Research_Manuscript_Phase1_Author_Review.pdf)

## Gap disposition

| Audit ID | Status | Result or blocker |
|---|---|---|
| A1 | CONFIRMED AND FIXED | The versioned launcher pins the verified app source, rejects an already loaded foreign package and verifies the loaded checkpoint and calibration policy. Legacy root commands remain documented as historical. |
| A2 | CONFIRMED AND FIXED | Focused tests confirm the 4/3 partial-batch weighting and verify corrected loss and gradients. The opt-in, isolated future mode uses explicit per-term denominators. The default historical mode and archived results are preserved. |
| B1 | REQUIRES NEW DATA | Image-group and exact-hash separation verified. Patient-level separation requires custodian linkage or a new patient-indexed cohort. |
| B2 | REQUIRES NEW DATA | The historical screened external cohort and exclusions are documented. Independent transportability requires a comparable locked cohort. |
| B3 | DOCUMENTED LIMITATION | Historical accepted errors and score-transfer limits are reported. Independent calibration and comparable-coverage verification require fresh data. |
| B4 | FUTURE EXPERIMENT | Corrected attribution in the manuscript. Shared-feature and additional matched classical controls remain future experiments. |
| B5 | DOCUMENTED LIMITATION | Prespecified comparison and post hoc follow-ups are distinguished. An untouched calibration cohort and fresh custodian-locked test remain needed for confirmatory claims. |
| B6 | REQUIRES CLINICAL REVIEW | Current education material, reference labels and mask evidence lack qualified review for stronger clinical claims. |
| B7 | DOCUMENTED LIMITATION | New editable and layout-verified outputs are ready for author review. Venue, authorship, funding/conflicts, ethics wording, artifact access and final submission approval remain open. |
| C1 | FUTURE EXPERIMENT | No representation or resolution change made. Test any proposed change under matched development and independent evaluation. |
| C2 | REQUIRES NEW DATA | Shortcut, label and acquisition explanations remain unverified. Case metadata and blinded clinical adjudication are needed. |
| D1 | NOT APPLICABLE | Personalized treatment is outside the educational scope. The manuscript distinguishes the module from individualized recommendation. |
| D2 | REQUIRES CLINICAL REVIEW | Quantitative tumor area remains gated. Independently reviewed brain and tumor outlines are required. |
| D3 | NOT APPLICABLE | Clinical deployment, 3D workflow and framework migration are outside Phase 1. The loopback research application behavior is preserved. |
| D4 | FUTURE EXPERIMENT | The broader grid remains separate from the nine-run historical study. No queue was started. |

## Changed files and artifacts

| Path | Purpose |
|---|---|
| [`experiments/launch_research_app_20261128.py`](../experiments/launch_research_app_20261128.py) | Canonical, source-pinned research launcher |
| [`src/tfbi_hqml/losses.py`](../src/tfbi_hqml/losses.py), [`src/tfbi_hqml/train.py`](../src/tfbi_hqml/train.py) | Term counts and isolated opt-in experimental aggregation in the root trainer |
| [`tests/test_research_app_entrypoint.py`](../tests/test_research_app_entrypoint.py), [`tests/test_experimental_window_loss.py`](../tests/test_experimental_window_loss.py) | Two launch regressions and three synthetic loss and isolation tests |
| [`.gitignore`](../.gitignore) | Keep new future-run artifacts outside source tracking |
| [`README.md`](../README.md), [`docs/phase1_reproduction.md`](phase1_reproduction.md), [`docs/phase1_gap_correction_completion.md`](phase1_gap_correction_completion.md) | Launch and test instructions, aggregation specification and completion record |
| [`tmp/final_project_publication/revise_phase1_gap_corrections.py`](../tmp/final_project_publication/revise_phase1_gap_corrections.py) | Local reproduction script for the author-review revisions |
| [`output/publication/Tumor_Detection_Research_Manuscript_Phase1_Author_Review.docx`](../output/publication/Tumor_Detection_Research_Manuscript_Phase1_Author_Review.docx), [`output/pdf/Tumor_Detection_Research_Manuscript_Phase1_Author_Review.pdf`](../output/pdf/Tumor_Detection_Research_Manuscript_Phase1_Author_Review.pdf) | Versioned author-review manuscript and matching PDF |
| [`output/phase1_gap_corrections`](../output/phase1_gap_corrections) | Test logs, workflow validation, loaded identity and reconstructed metrics |
