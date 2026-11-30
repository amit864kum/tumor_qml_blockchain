# Research treatment-options recommender architecture

**Candidate** `mri-phase10-treatment-v1` · **Rule and case schema** version 1 · **Release** 1.0.0 · **November 30, 2026**

The candidate links to a separate fictional-case workflow from the MRI homepage. The Phase 9 launcher and archive remain available. The Phase 10 launcher verifies its assets and invokes the unchanged final release loader. The original MRI model, Phase 3 raster guard, abstention cutoff, batch and montage routes, and clinician-attested educational lookup remain intact. [Phase 9 handoff](final_submission_handoff.md) · [Candidate launcher](../research_release/treatment_v1/launch.py)

| Boundary | Responsibility |
|---|---|
| MRI classification | The existing app runs the frozen seed-53 ResNet-50/PennyLane hybrid. One ranked result per guarded slice or reviewed panel. |
| Education | The existing `/medicine` lookup shows general NCI information after a separately selected diagnosis and attestation. |
| Fictional clinical-case workflow | `GET /treatment-options` provides the form. The case catalog supplies 20 authored profiles. `POST /treatment-options` accepts only a case ID from that catalog and a Boolean independent-confirmation field. The server resolves clinical facts locally. The route cannot consume images, predictions, scores, chart text or arbitrary profiles. |

The profile record contains a stable ID, display label, diagnosis, subtype, simulated clinician confirmation, fictional provenance and a map of coded clinical facts. The versioned catalog defines a finite set of values for each field and an explicit `unknown` value. Missing required fields and values marked unknown cause abstention. Optional fields are used only by the relevant branch, for example a surgery review for growing grade 1 meningioma. Drug interactions, allergies and organ function are represented by fictional specialist-review summaries. The engine does not calculate them from medicines, laboratory values or imaging. [Case catalog](../research_release/treatment_v1/cases.json) · [Field and rule schema](../research_release/treatment_v1/rules.json)

The evaluator checks independent confirmation, recorded confirmation, subtype, inconsistencies, safety or scope flags, essential facts and then matching conditions and evidence metadata. The outcome contains one of five states, matching facts and reasons, missing fields, concern labels and source links as applicable. It never ranks the options. The catalog deliberately includes near-identical profiles to make conditional behavior observable. A unit test changes the facts while preserving the same case ID and confirms that the result changes from observation to surgical evaluation. [Rule evaluator](../research_release/treatment_v1/engine.py) · [Tests](../research_release/treatment_v1/tests/test_treatment.py)

## Run on Windows

From the extracted candidate ZIP or project folder, use the 64-bit Python 3.12.3 CPU environment from the pinned lock. For a fresh virtual environment, follow the existing instructions using the extracted root as `$appRoot`. [Pinned setup](final_project_release_guide.md)

~~~powershell
$appRoot = 'D:/Tumor_quantam_machine_learning'
$studyPython = "$appRoot/.venv/Scripts/python.exe"
& $studyPython -B "$appRoot/research_release/treatment_v1/launch.py" --verify-only
& $studyPython -B "$appRoot/research_release/treatment_v1/launch.py"
~~~

Use your pinned interpreter's actual path for `$studyPython`. Open the local page and choose **Research Treatment-Options Recommender**. Verify `treatment_build=mri-phase10-treatment-v1` and `treatment_rules_version=1.0.0` at the status endpoint. [Local app](http://127.0.0.1:8511/) · [Status](http://127.0.0.1:8511/status)
