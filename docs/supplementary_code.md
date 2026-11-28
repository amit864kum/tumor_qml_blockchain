# Supplementary implementation and verification

Testing was initially deferred at the user's request, then performed after the instruction to continue. All **99 tests passed**, with no failures, errors, or skips. Four CLI entry points were checked. Five synthetic integration cases cover interrupted training, recovery, logit export, clean-validation temperature fitting, and application to an authorized synthetic test split. The supplementary runner now publishes completed exports atomically and preserves interrupted staging files. See the [test record](../data/runtime_checks/supplementary_test_report.json) and [JUnit results](../data/runtime_checks/supplementary_20261120.junit.xml).

An existing ResNet-50 M7 seed-17 checkpoint reproduced all 381 saved validation predictions with a maximum probability difference of zero. Validation-only calibration fitted temperature 0.6361, changing validation NLL from 0.2276 to 0.1766; the selected rule retained all validation cases. This is an in-sample fitting/compatibility check, not independent evidence of improved clinical performance. No final-test images were accessed for this check. The active training source snapshot and original internal-test report hash remain unchanged. See the [compatibility record](../data/runtime_checks/supplementary_validation_check.json).

The 189-run supplementary real-data suite has not been initialized or launched. Passing software tests does not supply its experimental results.

## Implemented paths

| Component | Entry point | Behavior |
|---|---|---|
| Standard pooling baseline | `supplementary_train --head global_linear --variant M1` | Final CNN feature map, global average pooling, four-class linear classifier; no attention/mask loss |
| Larger MLP | `supplementary_train --head larger_mlp --variant M1` or `M7` | Same attention pathway, 16-unit hidden representation, and shared output classifier; width configurable |
| Circuit architecture training | `supplementary_train --head quantum --wires 2/4/6 --layers 1/2/4` | Actual trainable analytic circuits, compatible quantum variants M2/M4/M6/M8, full checkpoint/recovery support |
| Classical controls | `supplementary_train --head matched_classical` | Same encoder, attention, angle dimension, readout initialization and representation-parameter budget as its paired circuit |
| Raw logit export | `evaluate --export-logits` | Saves four logits alongside probabilities and existing provenance |
| Temperature fitting | `calibration fit` | Clean validation evidence only, positive temperature fitted by NLL |
| Abstention | `calibration fit` and `apply` | Validation-selected confidence threshold; ties kept together; reject all if no threshold meets coverage/risk settings |
| Supplementary suite | `experiments/supplementary_suite.py` | Separate plans, source snapshots, training, validation export, optional calibration, recovery, artifact hashes; no automatic test access |

The 4-wire/2-layer classical comparator retains the original 24-parameter linear-plus-diagonal representation. Other wire/depth controls use a deterministic bias/affine/sinusoidal feature bank with exactly `3 * wires * layers` trainable coefficients. Parameter matching does not establish equal expressivity. Changing wire count also changes the bottleneck/readout dimensions; cross-wire effects are not isolated circuit-only effects. Matched comparisons within each setting use equal shared architecture and parameter budget.

The larger MLP is an additional capacity baseline and is not parameter matched to the 24-parameter circuit. The global pooling model deliberately omits the proposed attention design. Both are separate supplementary arms.

## Commands

Run from the repository root in the project environment. The regression command was executed as recorded above. The supplementary training and suite commands below remain usage examples; their real-data experiments have not been launched.

```powershell
python -m pytest tests experiments/tests TFBI_HQML_Results_07/tests -q
python -m tfbi_hqml.supplementary_train --config config.yaml --manifest data/splits/brisc_grouped_v3_e02_masks.csv --data-root data/raw/brisc2025/brisc2025 --run-dir data/supplementary/runs/resnet_global_seed17 --backbone resnet50 --variant M1 --head global_linear --seed 17 --verify-hashes --save-last-epoch --dataloader-workers 0
python experiments/supplementary_suite.py plan --output data/supplementary/suite_v1 --backbones resnet50 efficientnet_b0 mobilenet_v2 --seeds 17 29 53 --fit-calibration
python experiments/supplementary_suite.py run --output data/supplementary/suite_v1 --resume
```

The full supplementary plan has 189 runs: 162 paired wire/depth cells, nine pooling baselines, and 18 MLP baselines. Start with a tested pilot and resource review. This suite is not appended to the currently running 72-cell matrix.

Run `python experiments/continue_remaining.py --with-supplementary` to complete the core matrix and its report, verify the first supplementary run as a pilot, then resume the rest of the supplementary suite. Existing verified runs are retained. On Windows, `python experiments/keep_training_awake.py --continuation` follows the active pipeline through both suites and requests idle-sleep prevention only on AC power.

Once every supplementary run passes verification, the suite writes `verified_validation_runs.csv` and `validation_summary.json` under the suite directory. The report contains accuracy, macro precision, macro recall, and macro F1 by run and summarizes the metrics across seeds. These results use the validation partition.

The continuation and supplementary commands use scratch folders on the same drive as the project and suite output. On Windows, the Python installation may still reside on another drive.

Before the first supplementary run, the staged evaluator was updated to stream checkpoints during hashing and loading. The suite records both file hashes and preserves the original evaluator under `source_amendments/`.

For calibration, first export clean validation logits for a chosen checkpoint into a fresh directory:

```powershell
python -m tfbi_hqml.evaluate --config config.yaml --manifest data/splits/brisc_grouped_v3_e02_masks.csv --data-root data/raw/brisc2025/brisc2025 --checkpoint experiments/runs/resnet50_M7_seed17/best.pt --out-dir data/supplementary/calibration_inputs/resnet50_M7_seed17 --split validation --export-logits
python -m tfbi_hqml.calibration fit --predictions data/supplementary/calibration_inputs/resnet50_M7_seed17/predictions.csv --evaluation data/supplementary/calibration_inputs/resnet50_M7_seed17/evaluation.json --manifest data/splits/brisc_grouped_v3_e02_masks.csv --out-dir data/supplementary/calibration/resnet50_M7_seed17 --max-error 0.1 --min-coverage 0.5 --min-count 20
```

`calibration apply` takes `--calibration`, `--predictions`, `--evaluation`, `--manifest`, and a fresh `--out-dir`. Fit artifacts are bound to the exact checkpoint, manifest, config, run ID, and validation membership. Test predictions must already have authorized evaluation provenance. Application never adjusts temperature or threshold using test labels. Outputs are explicitly exploratory, separate from the frozen raw-probability results. Searched Wilson bounds are descriptive; they are not patient-level risk guarantees. Both calibration and threshold selection reuse the validation set that selected the model, which limits inference.

The current study continues using its original immutable source snapshot. No frozen configuration, source snapshot, old checkpoint, split, or reported scientific result was edited by this implementation step.
