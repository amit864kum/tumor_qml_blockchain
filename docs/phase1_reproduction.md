# Research application reproduction and experimental loss aggregation

## Verified application release

Use Python 3.12 and the [pinned CPU dependencies](../output/mri_final_working/reproducibility/runtime-win-cpu.txt). Run the versioned launcher by absolute path from any working directory. It imports the verified app tree explicitly. If a different `tfbi_hqml` is already loaded in the process, the launcher stops and identifies its origin. The app release and module path are reported at startup and by `/status`.

```powershell
$project = 'D:/Tumor_quantam_machine_learning'
python "$project/experiments/launch_research_app_20261128.py" --verify-only
python "$project/experiments/launch_research_app_20261128.py" --port 8503
```

The expected release is `mri-research-2026-11-28`, checkpoint `resnet50_M8_seed53`, temperature `0.6371225080051024`, and threshold `0.6886108776539789`. The expected checkpoint SHA-256 is `bfea1f7403329abec07b9961d7aa7723cf4b5b56a9178e5d348d6dbee67645ce` and the policy SHA-256 is `b898bb2ae151343d50a7e398e569232dc9f687b979b03bbdec8fe56dfeac6116`. The verified code also binds the checkpoint and policy to the study and validation manifests. Preserve `output/mri_final_working` with its model and data artifacts. The archive remains an independent historical release.

## Run the two software suites separately

Activate the study interpreter first. The suite uses distinct source trees and `PYTHONPATH` explicitly binds each suite to its corresponding sources. Run each `pytest` invocation in a separate Python process.

```powershell
Set-Location $project
$env:PYTHONPATH = "$project/src"
python -m pytest -ra -q -p no:cacheprovider --basetemp "$project/tmp/phase1_targeted_repro" tests/test_research_app_entrypoint.py tests/test_experimental_window_loss.py
python -m pytest -ra -q -p no:cacheprovider --basetemp "$project/tmp/phase1_root_repro"
Set-Location "$project/output/mri_final_working"
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'src')
python -m pytest -ra -q -p no:cacheprovider --basetemp "$project/tmp/phase1_working_repro"
```

The [browser verification scripts](../output/mri_final_working/docs/mri_multiple_image_workflow.md) can be used with the launcher on port 8505. Set `MRI_APP_URL` to that loopback URL. Write the verification JSON to a new directory so archived browser logs remain available. Test results establish behavior on tested cases. The classifier's empirical accuracy comes from the frozen predictions and experimental reports.

## Historical versus future loss aggregation

In the historical protected-loss path, base cross-entropy, eligible attention loss, eligible protected-view cross-entropy, and optional consistency contributions were added as microbatch means. The optimizer averaged those sums across the accumulation window. In a 4/4/3 window the individual base cross-entropy weights were `1/12`, `1/12`, and `1/9` respectively. The last group's per-image weight was `4/3` of an earlier group's. Auxiliary eligibility also varied by microbatch. The historical training-loss log weighted each microbatch objective by image count. It therefore summarizes a different aggregation from the protected-path gradient if microbatch sizes differ. The plain cross-entropy path already divided the summed loss by the number of images in the window.

The root trainer's optional `--experimental-window-loss` mode uses each term's own denominator over the whole accumulation window:

| Term | Denominator |
|---|---|
| Base cross-entropy | All images in the window |
| Attention BCE and Dice | Available masks with foreground surviving on the attention grid |
| Protected-view cross-entropy | Available masks with foreground after augmentation |
| Prediction and feature consistency | Eligible protected views, when enabled |

The coefficients and eligibility rules remain the same. A term with no eligible images contributes zero. Per-microbatch numerators are combined before backpropagation, so this opt-in mode retains the window's graphs and can use more memory. The corrected log averages each window objective weighted by its base image count. The mode requires a fresh path under `experiments/future_runs/`, a protected-loss variant, and no recovery or resume. New checkpoint and history metadata identify `eligible_image_window_v1` and `future_experiment_only`. The default remains historical and the verified app source tree is unchanged. Arithmetic and synthetic gradients are verified in tests. No accuracy measurement was made with this opt-in correction.
