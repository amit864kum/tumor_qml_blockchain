# Experiment notes template — complete one per reviewed model run

- Run ID:
- Date (UTC):
- Operator and reviewer:
- Protocol and code Git commit:
- Dataset source, download date, version, and source license:
- Original source patient identifiers availability:
- Audit ledger reference; ambiguous clusters reviewed:
- Frozen split manifest path + SHA-256:
- Config path + SHA-256:
- Ground-truth mask verification and coverage:
- Mask skips / weak labels / exclusion counts:
- CNN pretrained weights identity (no `--no-pretrained`):
- Backbone / variant / quantum configuration / seed:
- Full training command:
- Python / PyTorch / TorchVision / PennyLane versions:
- Device, GPU, RAM, CUDA drivers:
- Effective batch / accumulation / optimizer / LR schedule:
- Exact augmentation details; check medical plausibility:
- Training duration and memory:
- Validation macro-F1 and checkpoint filename:
- Calibration or decision-threshold fitting on validation only:
- Noteworthy bugs, deviations, adverse findings:
- Limitation disclosures and independent test restrictions:
- Signed human review and date:

**Never record synthetic smoke-test scores as BRISC experimental results.**
