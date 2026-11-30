# Phase 3 input validation test results

**Build `mri-input-staging-v1`** · November 29, 2026. The unit of this audit is an input file or reviewed crop. It measures the behavior of a basic input screen. [Input contract](phase3_input_validation_implementation.md)

## Gate outcomes

| Reference category | N | Rejected | Review required | Passed basic screen |
|---|---:|---:|---:|---:|
| Clearly invalid or outside the raster contract, synthetic | 18 | 18 | 0 | 0 |
| Manifest-listed BRISC development slices | 2,184 | 0 | 0 | 2,184 |
| Synthetic observable review conditions | 3 | 0 | 3 | 0 |
| Ambiguous generic quality patterns | 3 | 0 | 0 | 3 |

The first two rows form a descriptive gate confusion table for those controls and development files. All 2,184 development files passed. That is **0 observed false rejections** in this set. The controls cover known implementation conditions and do not estimate a population false-accept rate. Ambiguous patterns passed the basic screen without a claim that they represent usable MRI. [Input audit JSON](../output/phase3_mri_input/input_audit.json) · [Every development gate decision and file digest](../output/phase3_mri_input/development_gate_rows.json)

| Development study split | Glioma | Meningioma | Pituitary | No tumor | Pass / total |
|---|---:|---:|---:|---:|---:|
| Training | 588 | 156 | 318 | 741 | 1,803 / 1,803 |
| Validation | 156 | 31 | 14 | 180 | 381 / 381 |

Study membership uses the frozen `final_split` field. Some publisher paths contain `test` even though those files belong to the frozen development split. Each selected file matched its manifest SHA-256. No frozen historical test images were loaded, screened or used to select thresholds. [Frozen manifest](../output/mri_final_working/data/splits/brisc_grouped_v3_e02_masks.csv)

## What the synthetic controls showed

- **Rejected before inference:** black, white and uniform gray PNGs, a near-uniform PNG, a field with one bright artifact pixel, empty data, PNG with zero width, malformed PNG, bad PNG checksum, truncated PNG and JPEG, JPEG truncated before decoding with a terminator present, GIF, excess bytes, excess pixels, animated PNG, too-small edge and too-large edge. The tests inject a model that fails if its forward call is reached and assert that none receives one. [Fixture generators](../research_staging/mri_input_v1/fixtures.py) · [Pre-forward assertions](../research_staging/mri_input_v1/tests/test_input_quality.py)
- **Review without inference:** a 16×320 thin source shrank below the supported content geometry, transparent pixels did not represent an opaque export, and a 1,024×1,024 checkerboard lost useful intensity range after resize. Additional mocked cases verify that an unusable tensor or a mismatch with the qualified tensor also stops before forward. [Review rules](../research_staging/mri_input_v1/input_quality.py)
- **Intentionally unresolved:** strong random noise, a binary clipped pattern and a strongly blurred low-frequency pattern all passed. Their scalar contrast or intensity spread alone cannot show whether anatomy is present or low contrast is legitimate. A repetitive image can meet minimum information yet be unhelpful. Some irregular montages also evade the frozen grid heuristic. These are known gaps in content classification. [Limits](phase3_input_validation_implementation.md#limits-and-remaining-risks)

## Representative development examples

| Case | Evidence | Outcome |
|---|---|---|
| Highest black-pixel fraction | Validation meningioma `brisc2025_test_00311_me_ax_t1.jpg`, 69.38% of pixels exactly black | Passed |
| Lowest relative foreground contrast | Training glioma `brisc2025_train_00287_gl_ax_t1.jpg`, 48 levels between the fifth and 95th percentiles of intensities above 10 | Passed |
| Most rectangular source | Training no-tumor `brisc2025_train_02883_no_co_t1.jpg`, 187 × 369 | Passed |
| Smallest short edge | Training meningioma `brisc2025_test_00411_me_co_t1.jpg`, 174 × 230 | Passed |
| Largest long edge | Training meningioma `brisc2025_train_01394_me_ax_t1.jpg`, 1,275 × 1,427 | Passed |

All four classes and both development splits were represented. A separate synthetic low-contrast fixture with a 17-level foreground-to-background difference also passed, as did generated non-square images with large black backgrounds. The foreground intensity summary is descriptive and is not a rejection rule. Further short-edge, crop, clinical acquisition and out-of-distribution behavior remains unverified. [Profiles and examples](../output/phase3_mri_input/input_audit.json)

## Frozen prediction parity

The score comparison used four development slices per class per split sampled with seed `20261129`, plus the five boundary examples above. All **37** had exactly equal prepared tensors. The maximum score difference was **0.0** on the same CPU environment, with matching top classes and the same 34 accepted and three withheld classification decisions. The tolerance was `1e−6`, with exact tensor comparison. Gate passing and classifier acceptance are distinct. No disease-classification performance change was measured. [Parity rows](../output/phase3_mri_input/input_audit.json)

## Reproduce the audit and staging tests

From the repository root, use the pinned study interpreter. Set the audit destination to a fresh directory.

```powershell
python -B experiments/audit_mri_input_staging_v1.py --out-dir output/phase3_mri_input_recheck
python -B -m pytest -q -ra -p no:cacheprovider --basetemp tmp/phase3_mri_input/recheck_suite research_staging/mri_input_v1/tests
```

The script regenerates the tables, file hashes and controls, plus the blank PNG, mixed montage and frozen development reference used by the browser checks. [Regression report and browser instructions](phase3_regression_and_integrity_report.md)
