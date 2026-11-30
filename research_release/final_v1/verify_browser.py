"""Generate nonpatient examples and verify the actual final release in Chromium."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import Thread

from PIL import Image

from launch import HERE, ROOT, create_server, load_release


def write_examples(destination):
    from research_staging.mri_input_v1 import fixtures

    destination.mkdir(parents=True, exist_ok=False)
    slices = [fixtures.supported_pattern(), fixtures.supported_pattern(low_contrast=True)]
    for name, image in zip(("synthetic-a.jpg", "synthetic-b.jpg"), slices, strict=True):
        (destination / name).write_bytes(fixtures.encoded(image, "JPEG"))
    eight = Image.new("L", (896, 448))
    for index in range(8):
        # Keep the cells on a single black background to exercise proposal and review.
        cell = slices[0].point(lambda value: round(value * (1 - index / 25)))
        eight.paste(cell, (224 * (index % 4), 224 * (index // 4)))
    (destination / "synthetic-eight-panels.png").write_bytes(fixtures.encoded(eight))
    (destination / "synthetic-blank.png").write_bytes(fixtures.encoded(Image.new("L", (224, 224))))
    mixed, _ = fixtures.mixed_montage()
    (destination / "synthetic-mixed-montage.png").write_bytes(mixed)


def run_browser(loaded, output):
    guard, model, runtime, _, policy, _ = loaded
    examples = output / "examples"
    first = examples / "synthetic-a.jpg"
    content = first.read_bytes()
    baseline = guard.frozen.predict(model, content, policy=policy)
    reference = output / "browser_reference.json"
    reference.write_text(json.dumps({"case": {
        "audit_record": {"file_sha256": sha256(content).hexdigest()}, "runtime": runtime,
        "threshold": policy["threshold"], "live_scaled_scores": baseline["scores"],
        "abstained": baseline["abstained"],
    }}, indent=2) + "\n", encoding="utf-8")
    tests = ROOT / "output/mri_final_working/tests"
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js is required for browser verification.")
    with create_server(*loaded, 0) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        env = {**os.environ, "MRI_APP_URL": f"http://127.0.0.1:{http.server_port}"}
        checks = (
            (HERE / "verify_final_browser.cjs", output),
            (tests / "verify_mri_workflow.cjs", examples / "synthetic-eight-panels.png",
             first, examples / "synthetic-b.jpg", output / "workflow.json"),
            (tests / "verify_medicine_browser.cjs", first, output / "medicine.json", reference),
        )
        try:
            for command in checks:
                subprocess.run([node, *map(str, command)], env=env, check=True, timeout=240)
        finally:
            http.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--examples-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    loaded = load_release()
    if args.examples_only:
        write_examples(output)
    else:
        write_examples(output / "examples")
        run_browser(loaded, output)
