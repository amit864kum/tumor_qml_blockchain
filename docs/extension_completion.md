# Extension completion record

Updated 2026-11-20 following the instruction to complete the remaining project work. This record distinguishes implementation, measured analyses, long-running experiments, and evidence that cannot be recovered from anonymized files. The original minimum-study scope and results stay frozen.

The remaining specification code is implemented in a separate supplementary path: pooling and MLP baselines, configurable trainable circuits, parameter-budget controls, raw-logit export, temperature scaling, and abstention. Testing was performed after the user instructed continuation: **all 99 tests passed**, four CLIs were checked, and an existing checkpoint reproduced all 381 validation predictions exactly. See the [code guide](supplementary_code.md). The active 72-cell queue remains bound to its unchanged source snapshot; the new 189-run supplementary real-data suite has not been initialized or launched.

| Work | Current evidence | Remaining condition |
|---|---|---|
| Additional backbone and ablation training | Eight of 72 core runs verified at the 2026-11-20 18:26 IST recovery review; interrupted M3 resumed from epoch 3 | Finish remaining cells; use `python experiments/project_status.py` for live counts and queue ownership |
| External evaluation | All nine frozen models evaluated on 221 screened publisher-test images; 4,483 of 5,941 images quarantined across all publisher splits | Technical image-level batch complete; source/patient independence and clinical label accuracy unverified |
| Held-out attention | All nine models evaluated on 199 validation masks; two ambiguous masks withheld | Automated technical analysis complete; clinical adjudication remains unperformed |
| Circuit sensitivity | All three frozen M8 checkpoints evaluated for parameter noise and joint finite shots; 2/4/6-wire by 1/2/4-layer gradient grid completed | Recorded diagnostic scope complete; architecture gradient checks are initialization diagnostics, not retrained model comparisons |
| Patient provenance | Existing identifiers checked; publisher external documentation says original names and patient identifiers were not retained | Patient independence cannot be established from these files; source custodians would need to supply verified identity grouping |
| Mask quality | Exact-byte same-scan linkage, alignment, nonempty foreground, conflict withholding | Clinical annotation accuracy requires qualified expert review; no expert signature is invented |
| Educational information | Deterministic, versioned NCI evidence retrieval; overview-only API; uncertainty and request abstention | Clinical expert validation remains unperformed; module is research education only |
| Paper preparation | Anonymized three-page IEEEtran PDF compiled and visually reviewed; reporting crosswalk added | Authorship, affiliations, contributions, funding/conflicts, institutional determination, and conference requirements remain author decisions |

## Execute and resume

Run from the repository root in the tested project environment:

```powershell
python experiments/run_poststudy.py
python experiments/run_extension.py --init
python experiments/run_extension.py --run
python experiments/run_extension.py --status
python experiments/project_status.py --write
python experiments/continue_remaining.py
python experiments/build_extension_report.py
python experiments/build_paper_package.py
tectonic docs/submission/paper.tex --outdir output/pdf --keep-logs
python -m tfbi_hqml.clinical_information --label glioma
```

The post-study runner resumes verified outputs and records hashes in `data/extensions/poststudy_status.json`. The core extension uses an immutable source snapshot, matching config and manifest hashes, ImageNet initialization, the original 50-epoch/patience-seven stopping rule, and atomic epoch recovery. It never automatically opens the internal test. Run one instance of each runner at a time.

The continuation process waits for the running diagnostic batch, generates its report, and then executes the remaining core training sequentially. Its state is `data/extensions/remaining_work_status.json`; do not launch a second continuation while it is active. The frozen `config.yaml` still contains original planning-stage text so that existing checkpoint hashes remain valid. Current stage is recorded here and in the execution JSON files.

The live status command probes the OS queue lock rather than trusting a saved PID or RUNNING flag. If it reports `STOPPED_REQUIRES_RESUME`, the documented continuation command resumes saved epochs. Source snapshots, input hashes, full stopping rules, and completed outputs are retained. After all 72 cells pass verification, the report builder generates a 24-configuration manuscript appendix at `docs/submission/expanded_manuscript_appendix.md`. It refuses to create completed-study prose from an unfinished queue.

Windows idle standby paused the active training queue from 03:38 to 08:45 IST on 2026-11-21. Training resumed at wake. To keep a live Windows queue running during inactivity, use `python experiments/keep_training_awake.py` in a separate terminal. The process holds a temporary system idle-sleep request on AC power and releases it when the queue exits or AC is disconnected. Display and power-plan settings are preserved. Closing the lid or deliberately sleeping or shutting down Windows can still interrupt training. [Windows API documentation](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate)

Finalization also verifies all 72 distinct factorial cells, the 22 distinct diagnostic jobs, recorded checkpoint/output hashes, immutable training sources, configuration and manifest hashes, and the generated reports and manuscript appendix. A completed status string alone cannot mark the technical batch complete. The eight focused reporting, status, and completion-gate tests passed on 2026-11-20.

The expanded report now recalculates validation metrics from the saved predictions and checks every sample ID, label, and group against the frozen manifest. Use `python experiments/build_core_report.py --check-completed` to audit finished runs while training continues. On 2026-11-21 at 09:13 IST, all 15 completed runs passed this check. EfficientNet-B0 M1 seed 29 stopped at epoch 25 and selected epoch 18 with validation macro-F1 0.9331. The previously recorded full regression suite passed all 100 tests.

Author details remain unknown in `docs/submission/author_declarations.json`. Null fields are not declarations of no funding, no conflict, or ethics exemption. Expert clinical review and source-custodian identity evidence cannot be replaced by software tests.

## Review and publication handoffs

The [expert review packet](../data/clinical_review_packet/README.md) contains 1,057 training and 199 validation image–mask cases, plus four educational outputs. Image and mask identities are hashed. All expert decision, reviewer, qualification, and date fields are blank; preparing the worksheets is not completion of the expert review.

The file-based patient-provenance review is complete with an explicit unresolved-independence limitation. No original patient identifiers were recovered. Retain image-level scope and do not claim patient-level separation or clinical external validation.

The [verified venue shortlist and requirements](submission/venue_requirements.md) distinguishes future submission opportunities from expired deadlines. IJCNN 2027 is a candidate for author consideration, not a selected or paid venue. Its stated four-to-six-page standard and no-page-number rule mean the current three-page generic draft still needs a separate venue-specific revision after the expanded results are available.

The original nine accepted histories consumed about 48 CPU hours. Completing 66 additional cells requires sustained computation, potentially days. A prepared queue is not a completed experiment. Do not report queued cells as results.

## Interpretation and source records

BDNeuro-MRI v9 is [published with four compatible folder labels](https://data.mendeley.com/datasets/zwr4ntf94j/9). Its anonymized filenames cannot establish patient independence. Screening all BRISC classification images against the external release removes exact and perceptual candidates conservatively; remaining images are an image-level transportability test with residual provenance limitations.

The clinical module's supporting material is curated from [NCI adult CNS information](https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq) and [NCI pituitary information](https://www.cancer.gov/types/pituitary/patient/pituitary-treatment-pdq). It does not convert model probabilities into treatment advice. The optional 0.8 confidence gate is an unvalidated interface rule.

The anonymized paper follows the [IEEE author template guidance](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/). Venue-specific formatting and submission cannot be completed until a venue is selected. No paper has been submitted.
