# Phase 1 R03 — Paired resolution pilot results

**Complete through the paired Colab run. Retain 224 × 224 for M01 and close the 384 × 384 branch.** The supplied report records two classical ResNet-50 M1 arms on a Tesla T4 using seed 53 and the same 362 BRISC development validation slices. [Archived Colab comparison](../output/r03_colab/comparison.json) · [Colab run instructions](r03_colab_instructions.md)

## Paired Colab validation

| Metric | 224 × 224 | 384 × 384 |
|---|---:|---:|
| Accuracy | 93.92% (340/362) | 90.88% (329/362) |
| Macro F1 | 82.24% | 62.54% |
| Glioma recall | 96.38% (133/138) | 99.28% (137/138) |
| Meningioma recall | 54.84% (17/31) | 0.00% (0/31) |
| Pituitary precision | 50.00% (12/24) | 38.71% (12/31) |
| Pituitary recall | 92.31% (12/13) | 92.31% (12/13) |
| No-tumor slices ranked as tumor | 2/180 | 0/180 |
| No-tumor slices ranked as pituitary | 1/180 | 0/180 |
| Reported fitting time | 91.3 s | 183.8 s |

At 384, all 31 meningiomas were misclassified: 18 as pituitary, 10 as no tumor and 3 as glioma. The 384 arm failed three progression checks. Macro F1 fell by 19.71 percentage points, the number of correctly ranked meningiomas fell by 17, and pituitary precision fell by 11.29 percentage points. Pituitary recall held, and both no-tumor false-positive safeguards passed. [Fixed progression criteria](mri_resolution_pilot_protocol.md#progression-and-stopping-criteria)

Reconstructed accuracy, macro F1, and class metrics from the full and size-stratified confusion matrices. The stratum supports and the reported manifest, membership and six source digests match the local R03 artifacts. The checks support the aggregate comparison. Per-slice scores and checkpoint files were outside the supplied result, and the previously used validation split has unverified patient independence. [Archived report](../output/r03_colab/comparison.json)

## Earlier Windows CPU attempt

The Windows 224 × 224 arm completed six epochs on all 1,683 training slices in 17 min 26 s and saved a verified final checkpoint. The Windows 384 × 384 arm stopped during epoch four when available memory fell below the 1 GiB runtime headroom. The subsequent launch checks remained below the 2.42 GiB requirement. The GPU comparison used its own matched pair. [Windows launch record](../experiments/future_runs/resolution_r03_20261202_222817/launch.json) · [224 fit record](../experiments/future_runs/resolution_r03_20261202_222817/224/fit.json) · [Stop record](../experiments/future_runs/resolution_r03_20261202_222817/stopped.json)

## Launch and verification

The launcher runs the six-epoch 224 × 224 and 384 × 384 classical ResNet-50 M1 arms on the screened BRISC training split with seed 53. It verifies matching initial state digests before scoring either arm on the same 362 validation slices. It saves the final checkpoints, training histories, validation predictions, confusion matrices, class metrics, source-size strata and the prespecified progression decision in a separate `experiments/future_runs/resolution_r03_*` directory. The frozen release is separate from this development experiment.

Five targeted tests passed. They exercised the low-memory gate, evaluation order, initialization mismatch handling, progression criteria and reuse of the completed 224 × 224 arm. A separate software smoke check exercised the fit and evaluation entry points with a tiny synthetic fixture. The software checks provide no accuracy estimates. [Launcher](../experiments/dataset_audit/run_resolution_pilot.py) · [Regression tests](../experiments/tests/test_resolution_pilot.py) · [Fixed R01 protocol](mri_resolution_pilot_protocol.md)

## Archived Windows CPU continuation commands

Use the verified CPU study Python environment from the project root. Recheck the CPU preflight if moving to a host with materially different compute. The launch command rechecks resources automatically.

```powershell
$env:PYTHONPATH = (Resolve-Path '.\src').Path
python -B -m experiments.dataset_audit.run_resolution_pilot --check-only
```

Once the check passes, resume the existing experiment. The launcher verifies and reuses the completed 224 × 224 checkpoint, restarts the unfinished 384 × 384 arm from epoch one and evaluates both final checkpoints.

```powershell
python -B -u -m experiments.dataset_audit.run_resolution_pilot --resume 'experiments/future_runs/resolution_r03_20261202_222817'
```

## Google Colab option

The Colab notebook fits both resolutions on the same assigned hardware and saves recovery checkpoints to Drive. Its outputs form a fresh matched comparison on the same screened development split. [Colab files and instructions](r03_colab_instructions.md)
