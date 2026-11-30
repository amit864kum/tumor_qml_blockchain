# Final project verification

**Tested build** · `mri-final-research-v1` on Windows, Python 3.12.3, PyTorch 2.10.0+cpu, Node.js 22.23.2, Playwright 1.62.1 and Chrome 158.0.8127.38.

| Suite | Passed | Failed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Complete project-root Python suite | 123 | 0 | 0 | [JUnit](../output/phase9_final_research_verification/root.xml) |
| Complete verified working-source Python suite | 144 | 0 | 0 | [JUnit](../output/phase9_final_research_verification/frozen.xml) |
| Phase 3, Phase 4, Phase 6, Phase 7 and final-release Python suites | 108 | 0 | 0 | [JUnit](../output/phase9_final_research_verification/targeted.xml) |
| Final Chrome scenarios | 3 | 0 | 0 | [Guard and notice](../output/phase9_final_research_verification/browser/release-browser.json) · [Workflow](../output/phase9_final_research_verification/browser/workflow.json) · [Education](../output/phase9_final_research_verification/browser/medicine.json) |
| Portable startup and localhost smoke | 1 | 0 | 0 | [Startup and real HTTP results](../output/phase9_final_research_verification/portable-startup.json) |

Counts are per suite and can overlap. Python verification covers source/import correctness, input and eligibility guards, training arithmetic on fixtures, metrics and release fail-closed checks. No real-data training was performed. Browser checks exercised blank rejection with no ranking, mixed batch and montage isolation, eight original-resolution reviewed panels, exact crop identity, single/batch/panel parity and the attestation/reset gate for five education records. Eight invalid education queries were denied and image workflows triggered zero education queries.

The shared Phase 3 gate screened **2,184 permitted BRISC development slices** with zero rejections or review stops. **37** paired slices had exact preprocessing tensors and zero observed score differences against the frozen predictor, with identical ranks and decisions. The live final release also reproduced the frozen predictor's scores on synthetic inputs. The portable launch succeeded from a different working directory with the legacy root source on `PYTHONPATH`. Its real HTTP checks observed one accepted synthetic input, one abstention and a 422 blank rejection with no scores or label. The installed environment passed `pip check`. A fresh dependency download and install were not rehearsed. Integrity verification matched **149** pre-existing files, the archive, checkpoint and policy, and reconstructed **12** historical evaluations from saved predictions. [Development gate and parity](../output/phase9_final_research_verification/development/input_audit.json) · [Frozen integrity](../output/phase9_final_research_verification/integrity.json)

## Commands

First set `$repo` and `$studyPython` as in the [release guide](final_project_release_guide.md). Use a new evidence directory and temporary paths for a re-run.

```powershell
$qa = "$repo/output/final_research_recheck"
New-Item -ItemType Directory -Path $qa
Set-Location $repo
$env:PYTHONPATH = "$repo/src"
& $studyPython -B -m pytest -q -ra -p no:cacheprovider --basetemp "$qa/root-temp" --junitxml "$qa/root.xml"
Set-Location "$repo/output/mri_final_working"
$env:PYTHONPATH = "$repo/output/mri_final_working/src"
& $studyPython -B -m pytest -q -ra -p no:cacheprovider --basetemp "$qa/frozen-temp" --junitxml "$qa/frozen.xml"
Set-Location $repo
& $studyPython -B -m pytest research_staging/mri_input_v1/tests research_staging/patient_eval_v1/tests research_staging/mrrate_metadata_v1/tests experiments/dataset_audit/tests research_release/final_v1/tests -q -ra -p no:cacheprovider --basetemp "$qa/targeted-temp" --junitxml "$qa/targeted.xml"
& $studyPython -B experiments/verify_mri_input_staging_integrity.py --output "$qa/integrity.json"
```

On a Windows machine with Node.js and Chrome installed, use a pinned Playwright package. Adjust the Chrome path to the installed executable. If Playwright is already installed, point `PLAYWRIGHT_MODULE` at that pinned package and skip the npm command.

```powershell
& npm.cmd install --prefix "$qa/browser-tools" --no-save playwright@1.62.1
$env:PLAYWRIGHT_MODULE = "$qa/browser-tools/node_modules/playwright"
$env:CHROME_EXECUTABLE = 'C:/Program Files/Google/Chrome/Application/chrome.exe'
& $studyPython -B -u "$repo/research_release/final_v1/verify_browser.py" "$qa/browser"
```

The browser runner also works from the portable release when invoked by its absolute path. The optional development parity check needs the existing locally permitted BRISC development exports. The release does not distribute those files.

```powershell
& $studyPython -B experiments/audit_mri_input_staging_v1.py --out-dir "$qa/development"
```

The software checks and parity results describe behavior on verified fixtures and development inputs. Clinical classifier performance has no new evaluation in this phase.
