# BRISC 2025: dataset audit and leakage-aware split proposal

This is an **implementation starter**, not a completed audit of BRISC. It does not download or modify the source data, and it does not certify patient independence. All splits it generates are explicitly **PROVISIONAL**.

## Dataset

Official dataset: https://www.kaggle.com/datasets/briscdataset/brisc2025

Paper: Fateh et al., *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*, *Scientific Data* (2026), https://doi.org/10.1038/s41597-026-06753-y

The paper reports 6,000 class images (5,000 train/1,000 test) and 4,793 tumor image-mask pairs. Its source files lack comprehensive patient identifiers. BRISC was curated from the Nickparvar collection that itself aggregates figshare/Cheng, SARTAJ, and Br35H. The dataset authors already performed de-duplication; this script independently screens the release and reports any remaining candidate overlap.

## How to run

1. Download and unzip the official dataset, preserving `brisc2025/classification_task/` and `brisc2025/segmentation_task/`. Record the Kaggle dataset version downloaded.
2. Put the audit script and `requirements.txt` in the same folder. In a Colab notebook with the dataset files available:

```python
%pip install -r requirements.txt
```

3. Run the script, substituting your actual folder location:

```bash
python audit_brisc.py --root /content/brisc2025 --out /content/brisc_audit_output --phash-radius 6
```

`--phash-radius 6` matches the project protocol (`config.yaml`); the script default is 8. Other defaults include NCC 0.97 and SSIM 0.94 for provisional grouping, NCC 0.90 for flagging remaining candidates, eight dihedral orientations, and seed 20261105.

On a Kaggle notebook the root often looks like `/kaggle/input/brisc2025/brisc2025`, but inspect your mounted input directory first. The script accepts either a folder containing `brisc2025/` or the inner `brisc2025/` folder.

## Outputs

- `inventory.csv`: each original classification sample, image checksums, class, original split, plane and mask status.
- `mask_issues.csv`: missing/incorrect masks, dimension errors, or suspicious foreground area.
- `invalid_files.csv`: unreadable images or contradictory filenames.
- `manifest_checksum_issues.csv`: emitted when the downloaded manifest has usable `relative_path` and `sha256` fields. Check `audit_report.json` for the status of that check. If the candidate count exceeds `--max-candidates`, the script aborts. Review the limits and thresholds before rerunning.
- `duplicate_candidates.csv`: exact and perceptual candidate pairs, transformed matching scores and provisional grouping decisions.
- `label_conflict_groups.json`: quarantined group labels requiring inspection.
- `inventory_with_groups.csv`: image-to-duplicate-group mapping.
- `PROVISIONAL_splits.csv`: group-aware roughly 4/6 train, 1/6 validation, 1/6 test assignments.
- `provisional_split_counts.csv`: counts per split/class.
- `audit_report.json`: all audit summaries, limitations, and the NOT FINAL status.

## Important: how to finalize

**Do not use the provisional split directly as a paper's clean test set.** Before freezing the partitions, inspect candidate duplicates manually, resolve conflicting labels and mask problems, match recoverable patient/source IDs, and independently compare the release to the source datasets. The automated detector can miss differently cropped images, same-patient different slices, and harder transformations; it may also generate false candidate pairs.

The optional `--patient-map` accepts a CSV with `relative_path,source_patient_id`, where IDs should include source namespace such as `figshare:0025`. It groups all mapped images of the same person. **Do not invent patient IDs from filenames or image indices**. A verified source mapping is needed; filenames alone do not identify patients.

After reviewing results, follow the [ledger workflow](../03_DATASET_AUDIT_README.md) and [split generator instructions](../../docs/04_DATA_SPLITS_README.md). Keep verified patient IDs in the reviewed ledger even if you supplied them to this script through `--patient-map`. Use `StratifiedGroupKFold` on training/validation groups for model development if needed. No augmentation or feature normalization fitting should occur before splitting.

## On preprocessing

Do not overwrite the JPEGs or mask PNGs. In your PyTorch DataLoader, resize while preserving the aspect ratio and pad to 224 × 224. Convert MRI L to 3 channels for ImageNet-pretrained backbones; use ImageNet mean/std for image normalization. Resize masks using nearest-neighbor sampling and transform images/masks identically. Only apply random augmentation to the training split. Do not use mask pixels as inputs to the classifier at inference.

## Scientific caution

A duplicate-audited split is not the same as a patient-independent split. If patient identity is not fully recoverable, describe it as a **duplicate-grouped image-level split with residual risk of patient overlap**. External test data must be checked for provenance and overlap with BRISC before treating it as independent.

## New to Python? Use the Colab notebook

Open `BRISC_Audit_Colab.ipynb` in Google Colab and execute its cells in order. Create a ZIP with `brisc_audit_starter/` at its root and upload it when prompted. The notebook downloads BRISC through KaggleHub (subject to its current access requirements), runs the audit, displays a report, and offers the generated CSVs as a downloadable ZIP. Colab runtimes have finite resources and may reset; save the reports after running.

## Smoke test status

The audit script passed a synthetic local smoke test on 36 generated sample images, including a mirrored train/test duplicate. **No actual BRISC images have been processed in this environment.**
