# BDNeuro replay correction and remaining model limits

The replay verifier now checks any score, rank, or acceptance disagreement against the frozen single-image predictor. It verifies the release and input hashes and flags a disagreement that persists with batch size one. The verifier writes a separate evidence file. The cutoff and historical scores retain their original interpretation.

## Verified results

- The verifier checked all 4,160 saved upload results. The app and batched reference agreed on 4,159 ranks and decisions. For `meningioma_train_00873.jpg`, both ranked no tumor first. The app and single-image reference matched exactly and accepted the result. The batched reference abstained after a score change of about 0.00000068 on the 0–1 scale. The top-ranked class was wrong relative to the dataset label in both cases. [Parity results](../output/bdneuro_train_full_replay/correction_verification/parity.json)
- All 10 targeted tests passed, including cutoff regressions, the existing future-training loss tests, and startup/source resolution tests. The integrity check matched 149 prior file hashes and reconstructed 12 historical evaluations. [Tests](../output/bdneuro_train_full_replay/correction_verification/tests.xml) · [Integrity check](../output/bdneuro_train_full_replay/correction_verification/integrity.json)

From the repository root, use the pinned study interpreter and a fresh output filename:

```powershell
& $studyPython -B -m experiments.dataset_audit.verify_bdneuro_batch_parity --predictions 'output/bdneuro_train_full_replay/predictions.csv' --output 'output/bdneuro_train_full_replay/parity-recheck.json'
```

## Model issues that still need evidence

- **Meningioma and other ranking errors.** The frozen model ranked 543 of 1,035 meningioma-labeled files incorrectly. The complete folder replay found 986 wrong top ranks, including 741 accepted errors. Twelve wrong ranks occurred on exact matches to the model’s training images. The replay cannot establish which individual labels or acquisition differences explain these errors. [Replay and confusion matrix](../output/bdneuro_train_full_replay/README.md)
- **Training arithmetic.** The root trainer already provides the tested `--experimental-window-loss` correction for protected-loss experiments. Its effect on accuracy remains unmeasured. [Loss correction](phase1_reproduction.md)
- **Generalization and score reliability.** A new experiment requires authorized patient-linked studies covering all four classes, with adjudicated labels and comparable acquisitions. Keep linked studies together, audit overlap with development sources, and lock a patient-disjoint test cohort before model selection. Fit any new score policy on separate development patients and compare accepted errors and coverage alongside class performance. The local data do not establish that study design. [Patient-level protocol](patient_level_evaluation_protocol.md) · [Data requirements](phase5_remaining_clinical_validation_blockers.md)
