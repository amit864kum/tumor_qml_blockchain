"""Run the focused MRI classification and medicine-options demonstration."""

import argparse
import csv
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from research_release.treatment_v1 import launch as treatment
from research_release.demo_v1.reference import Reference, load_reference
from research_release.demo_v1.reference_http import attach_reference, reference_only_server


DEMO_STATUS = {"demo_build": "mri-core-demo-v1", "segmentation_overlay_enabled": False}
AREA_START = b"<h4>Slice tumor area</h4>"
AREA_END = b'<small class="outline-legend"></small>'


def create_server(loaded, recommender, port):
    guard, model, runtime, medicine, policy, _ = loaded
    app = treatment.create_server((guard, model, {**runtime, **DEMO_STATUS}, medicine, policy, None),
                                  recommender, port)

    class Handler(app.RequestHandlerClass):
        def send_content(self, status, media_type, content):
            if status == 200 and media_type.startswith("text/html") and urlsplit(self.path).path == "/":
                # Keep the fields that the frozen renderer fills, inside a hidden group.
                start = content.index(AREA_START)
                end = content.index(AREA_END, start) + len(AREA_END)
                content = content[:start] + b"<div hidden>" + content[start:end] + b"</div>" + content[end:]
            super().send_content(status, media_type, content)

    app.RequestHandlerClass = Handler
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8511)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "data/medical_reference")
    args = parser.parse_args()
    try:
        reference = load_reference(args.reference_dir)
    except (OSError, csv.Error, TypeError, ValueError, KeyError, AttributeError) as exc:
        reference = Reference(error=str(exc))
    try:
        loaded, recommender = treatment.load_candidate()
    except (OSError, ImportError, RuntimeError, ValueError, KeyError) as exc:
        if args.verify_only:
            raise
        print(f"Prediction unavailable. {exc}", file=sys.stderr, flush=True)
        app = reference_only_server(reference, args.port)
    else:
        print(json.dumps({**loaded[2], **DEMO_STATUS, "reference_scenarios": len(reference.scenarios),
                          "reference_supportive_records": len(reference.supportive),
                          "reference_sources": len(reference.sources), "reference_papers": len(reference.papers),
                          "reference_rules_error": reference.rules_error,
                          "reference_missing_files": reference.missing_files,
                          "reference_validation_error": reference.error}), flush=True)
        if args.verify_only:
            return
        app = attach_reference(create_server(loaded, recommender, args.port), reference)
    with app:
        print(f"MRI research demo: http://127.0.0.1:{app.server_port}/", flush=True)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
