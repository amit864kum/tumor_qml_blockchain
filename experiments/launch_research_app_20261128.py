"""Launch the verified 2026-11-28 MRI research application from any directory."""

import argparse
import importlib
import json
import sys
from pathlib import Path


RELEASE = Path(__file__).resolve().parents[1] / "output/mri_final_working"
RUN_ID = "resnet50_M8_seed53"
CHECKPOINT_SHA256 = "bfea1f7403329abec07b9961d7aa7723cf4b5b56a9178e5d348d6dbee67645ce"
POLICY_SHA256 = "b898bb2ae151343d50a7e398e569232dc9f687b979b03bbdec8fe56dfeac6116"


def pin_verified_source():
    source = (RELEASE / "src").resolve()
    expected = source / "tfbi_hqml/mri_app.py"
    if not expected.is_file():
        raise RuntimeError(f"Verified application source is missing: {expected}")
    for name, module in tuple(sys.modules.items()):
        if name == "tfbi_hqml" or name.startswith("tfbi_hqml."):
            origin = getattr(module, "__file__", None)
            if not origin or not Path(origin).resolve().is_relative_to(source / "tfbi_hqml"):
                raise RuntimeError(f"Foreign package already loaded: {name} from {origin}")
    sys.path.insert(0, str(source))
    return expected


def import_verified_app():
    expected = pin_verified_source()
    app = importlib.import_module("tfbi_hqml.mri_app")
    if Path(app.__file__).resolve() != expected:
        raise RuntimeError(f"Unexpected application module: {app.__file__}")
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8503)
    parser.add_argument("--verify-only", action="store_true", help="Load and verify without serving")
    args = parser.parse_args()
    app = import_verified_app()
    manifest = RELEASE / "data/splits/brisc_grouped_v3_e02_masks.csv"
    selection = RELEASE / "data/manifests/test_selection_record.json"
    checkpoint = RELEASE / app.DEFAULT_CHECKPOINT
    policy_file = app.DEFAULT_POLICY
    if app.digest(checkpoint) != CHECKPOINT_SHA256 or app.digest(policy_file) != POLICY_SHA256:
        raise SystemExit("The checkpoint or policy differs from the pinned research release")
    app.torch.set_num_threads(2)
    model, run_id, digest = app.load_selected_model(checkpoint, selection, manifest, include_digest=True)
    if run_id != RUN_ID or digest != CHECKPOINT_SHA256:
        raise SystemExit("Unexpected loaded checkpoint identity")
    runtime = app.checkpoint_status(RELEASE, run_id, digest)
    runtime.update(app.verify_frozen_default(RELEASE, runtime, policy_file))
    if runtime["policy_sha256"] != POLICY_SHA256:
        raise SystemExit("Unexpected loaded policy identity")
    policy = app.load_score_policy(policy_file, run_id, checkpoint, selection, manifest)
    medicine = RELEASE / "data/clinical_knowledge_base/medicine_reference.json"
    if not medicine.is_file():
        raise SystemExit(f"Missing educational reference: {medicine}")
    area_model, brain_approved = app.load_area_model(RELEASE / "data/slice_segmentation", manifest)
    runtime.update(app_release="mri-research-2026-11-28", module_path=str(Path(app.__file__).resolve()))
    print(json.dumps({**runtime, "temperature": policy["temperature"], "threshold": policy["threshold"]}),
          flush=True)
    if not args.verify_only:
        try:
            app.serve(model, runtime, args.port, medicine, area_model, brain_approved, policy=policy)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
