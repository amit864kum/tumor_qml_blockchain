# Backbone and ablation extension

The trainer and evaluator support ResNet-50, EfficientNet-B0, and MobileNetV2. Each backbone uses its final spatial feature map, a shared attention-pooling design, a four-dimensional bottleneck, and either the matched classical representation or the four-qubit analytic circuit.

| Variant | Head | Mask supervision | Protected-view CE and consistency |
|---|---|---|---|
| M1 | Classical | Off | Off |
| M2 | Quantum | Off | Off |
| M3 | Classical | On | Off |
| M4 | Quantum | On | Off |
| M5 | Classical | Off | On |
| M6 | Quantum | Off | On |
| M7 | Classical | On | On |
| M8 | Quantum | On | On |

The augmentation-only control retains the M8 head, mask supervision, and protected-view CE. Its JS and feature-consistency terms are disabled. The variant flags are checked against the original configuration.

ResNet-50 retains its original state-dictionary layout and IMAGENET1K_V2 weights. EfficientNet-B0 uses IMAGENET1K_V1 weights and MobileNetV2 uses IMAGENET1K_V2 weights. The fixed project preprocessing applies to every backbone. Fine-tuning unfreezes the final encoder module for each backbone, identically across matched arms. For the mobile and efficient encoders, this is the final convolutional feature module.

## Running an extension

Run from the workspace root with the project environment selected. Prepare a fresh core run with the existing tracker, then use its generated command and add the perturbation-review argument when mask or background supervision is enabled.

```powershell
python experiments/manage_experiments.py prepare --run-id efficientnet_b0_M4_seed17 --config config.yaml --manifest data/splits/brisc_grouped_v3_e02_masks.csv --data-root data/raw/brisc2025/brisc2025
python -m tfbi_hqml.train --config config.yaml --manifest data/splits/brisc_grouped_v3_e02_masks.csv --data-root data/raw/brisc2025/brisc2025 --backbone efficientnet_b0 --variant M4 --seed 17 --verify-hashes --perturbation-review data/manifests/perturbation_review.json --run-dir experiments/runs/efficientnet_b0_M4_seed17 --save-last-epoch --dataloader-workers 0
```

M1 and M2 use classification supervision. M3–M8 require verified training masks and a review record bound to the manifest and configuration. Baseline and mask-only arms avoid constructing protected views when that objective is disabled. Controls stay outside the core registry.

The completed nine-run study has already exposed the internal test results. Future experiments using that partition must be labeled exploratory. Independent confirmation requires a separately justified untouched cohort.

## Completed-study reproducibility

The exact evaluator source for the completed study is preserved at `data/e03/frozen_evaluate.py`, with the hash from the original selection record. The locked-study runner uses that snapshot if the active evaluator has evolved. The frozen evaluation entry point loads the snapshot within the package so its original relative imports work.

Verification on 2026-11-20 passed all 45 tests, including synthetic training interruption, recovery, and evaluation for the added paths. The existing M7 seed-17 checkpoint also reproduced all 381 validation predictions with a maximum probability difference of zero; see the [compatibility record](../data/e03/extension_legacy_validation_check.json). Reverification of the completed study retained the exact test-comparison SHA-256 `0aeb90373d4fc8acc0e3e2884e2729a5aa4295ba5d9000b2be83dca75fd27183`.

The completed minimum-study artifacts remain distinct from the extension implementation. Additional real-data backbone and ablation runs have not been performed by this implementation step.
