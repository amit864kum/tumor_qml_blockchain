# Supporting File 03 — BRISC Dataset Audit Ledger

## Purpose

`03_dataset_audit.csv` is a **blank per-image audit template**, not a completed BRISC audit. Its header has 34 fields covering image provenance, checksums, class, MRI plane, mask checks, duplicate groups, overlap alerts, and final human review. `dataset_audit.csv` is an identical alias for easy integration with the project structure.

The project **has not run the official BRISC images through the audit** in this workspace. Accordingly, these files do not contain reported duplicate counts, accepted subject IDs, mask-to-image matches, or approved train/validation/test splits.

## How to populate the ledger from the workspace root

1. Download the official dataset from <https://www.kaggle.com/datasets/briscdataset/brisc2025>. Keep `classification_task` and `segmentation_task` folders intact and note the actual Kaggle dataset version.
2. Install the standalone audit dependencies with `python -m pip install -r TFBI_HQML_Supporting_03/brisc_audit_starter/requirements.txt`. The [Colab notebook](brisc_audit_starter/BRISC_Audit_Colab.ipynb) can also run the screening step.
3. Run the initial screening:

```bash
python TFBI_HQML_Supporting_03/brisc_audit_starter/audit_brisc.py --root data/raw/brisc2025 --out data/audit_output --phash-radius 6
```

`--phash-radius 6` applies the protocol threshold in `config.yaml` (`data_audit.phash.hamming_distance_candidate_threshold`); the script's own default is 8. Use the extracted folder containing `classification_task/` as the data root in subsequent preflight and training commands, even if the screening script accepted an outer wrapper.

4. Convert the screening results into the per-image ledger:

```bash
python TFBI_HQML_Supporting_03/generate_03_dataset_audit.py --audit-dir data/audit_output --out data/manifests/03_dataset_audit.draft.csv --version YOUR_ACTUAL_DOWNLOAD_VERSION
```

5. Inspect the candidate pairs in `data/audit_output/duplicate_candidates.csv`, mask quality flags, checksum mismatches and suspected label conflicts. Record review findings in the ledger. Do not blindly approve automatic duplicate candidates, and do not interpret patient IDs from filenames.
6. Trace original source/patient metadata where possible. Treat *patient-level independence as unverified* when identifiers are unavailable.
7. Keep the draft. Write reviewed, accepted rows to `data/manifests/03_dataset_audit.csv` and retain a separate exclusions ledger. Approve `final_split` entries **only after** reviewing duplicate clusters and provenance; do not move an identified subject or duplicate cluster across partitions. Freeze a separate split manifest with `generate_04_data_splits.py` (see [split instructions](../docs/04_DATA_SPLITS_README.md)), which writes `data/splits/brisc_grouped_v1.csv` with its `.csv.sha256` and `.summary.json` companions.

## Important BRISC-specific caution

The released classification dataset and segmentation dataset are separate tasks. A segmentation mask with a similar filename or folder structure **does not, by itself, establish a verified mask-to-classification-image pairing**. The code deliberately marks `cross_task_mask_linkage_status` as `UNVERIFIED_SAME_SCAN` even if a mask filename exists and its pixels seem plausible. Confirm such linkages against original source metadata and/or validated image identity before using them for N1 mask supervision. If no defensible link exists, treat segmentation images and classification images as distinct datasets and avoid leakage across splits through their shared source collections.

The screening script inventories the classification folders, screens duplicates within that inventory, and checks candidate masks by path and basic image properties. It does not exhaustively inventory segmentation images or screen independent sources. Before approving cross-task masks or auxiliary data, build a separate segmentation inventory and review cross-task exact/near matches, aligned overlays, and provenance. The screening script can provisionally merge candidate links. Review merged and flagged pairs, reconcile transitive clusters, and record accepted and rejected links. If screening aborts at the candidate limit, review the limit and thresholds, record any change, and rerun screening before building the ledger. The ledger generator resets patient identifiers to blank, so carry verified IDs from the source mapping into the reviewed ledger. Verify the downloaded release manually if the optional publisher checksum check is unavailable.

## Interpretation of key fields

- `file_sha256`, `decoded_pixel_sha256`: mechanical exact-duplicate screens.
- `duplicate_group_id`: automatically inferred grouping, **provisional until reviewed**.
- `duplicate_group_crosses_original_splits`: requires scrutiny when true.
- `duplicate_candidates_needing_review`: number of perceptual candidates flagged for manual review.
- `cross_task_mask_linkage_status`: explicit verification state; never infer a pairing from filename alone.
- `source_patient_id`: blank until recovered from authoritative source metadata.
- `provisional_split`: algorithmic suggestion, **not the final test split**.
- `final_split` and `final_split_approved`: intentionally blank / false until audit approval.

## Outputs included in package

- `03_dataset_audit.csv` — header-only template.
- `dataset_audit.csv` — identical alias.
- `generate_03_dataset_audit.py` — creates the populated, automated-but-unapproved ledger from screening results.
- `brisc_audit_starter/` — previous first-stage screening script, notebook, and dependencies.
- `03_DATASET_AUDIT_README.md` — these instructions.

## Acceptance checklist for completion

- Official release and checksum manifest identified.
- Unreadable files, broken masks and inconsistent labels investigated.
- All cross-original-split confirmed duplicate matches resolved or grouped.
- Candidate near-duplicates independently reviewed and false positives recorded.
- Recovered same-patient images grouped when feasible.
- Segmentation/classification pairing proven before N1 mask use.
- Final partition manifest signed off and hash recorded, with no model tuning on its test split.

**Status: TEMPLATE READY; REAL BRISC AUDIT AND APPROVAL NOT YET COMPLETED.**
