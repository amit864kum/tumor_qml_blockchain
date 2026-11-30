"""Launch the Phase 3 input-validation research build on localhost."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

from launch_research_app_20261128 import (
    CHECKPOINT_SHA256, POLICY_SHA256, RELEASE, RUN_ID, import_verified_app,
)


PROJECT = Path(__file__).resolve().parents[1]
BUILD = PROJECT / "research_staging/mri_input_v1"


def verify_shared_sources():
    evidence = json.loads((BUILD / "frozen_sources.json").read_text(encoding="utf-8"))
    for relative, expected in evidence.items():
        with (RELEASE / relative).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Frozen dependency differs from staging v1: {relative}")


def load_staging():
    verify_shared_sources()
    app = import_verified_app()
    sys.path.insert(0, str(PROJECT))
    from research_staging.mri_input_v1 import input_quality, server

    if (Path(server.__file__).resolve() != BUILD / "server.py"
            or Path(input_quality.__file__).resolve() != BUILD / "input_quality.py"):
        raise RuntimeError("Staging module origin differs from the v1 research build.")
    if input_quality.ImageFile.LOAD_TRUNCATED_IMAGES:
        raise RuntimeError("The staging decoder must use strict truncation checks.")

    manifest = RELEASE / "data/splits/brisc_grouped_v3_e02_masks.csv"
    selection = RELEASE / "data/manifests/test_selection_record.json"
    checkpoint = RELEASE / app.DEFAULT_CHECKPOINT
    policy_file = app.DEFAULT_POLICY
    if app.digest(checkpoint) != CHECKPOINT_SHA256 or app.digest(policy_file) != POLICY_SHA256:
        raise RuntimeError("The checkpoint or policy differs from the pinned research release.")
    app.torch.set_num_threads(2)
    model, run_id, digest = app.load_selected_model(checkpoint, selection, manifest, include_digest=True)
    if run_id != RUN_ID or digest != CHECKPOINT_SHA256:
        raise RuntimeError("Unexpected loaded checkpoint identity.")
    runtime = app.checkpoint_status(RELEASE, run_id, digest)
    runtime.update(app.verify_frozen_default(RELEASE, runtime, policy_file))
    if runtime["policy_sha256"] != POLICY_SHA256:
        raise RuntimeError("Unexpected loaded policy identity.")
    policy = app.load_score_policy(policy_file, run_id, checkpoint, selection, manifest)
    medicine = RELEASE / "data/clinical_knowledge_base/medicine_reference.json"
    area_model, _ = app.load_area_model(RELEASE / "data/slice_segmentation", manifest)
    runtime.update(app_release=server.BUILD_ID, input_guard=1, use="research_only",
                   module_path=str(Path(server.__file__).resolve()),
                   frozen_module_path=str(Path(app.__file__).resolve()))
    return server, model, runtime, medicine, policy, area_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8506)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    server, model, runtime, medicine, policy, area_model = load_staging()
    print(json.dumps({**runtime, "temperature": policy["temperature"], "threshold": policy["threshold"]}), flush=True)
    if not args.verify_only:
        with server.create_server(model, runtime, args.port, medicine, policy=policy, area_model=area_model) as http:
            print(f"MRI input staging: http://127.0.0.1:{http.server_port}", flush=True)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
