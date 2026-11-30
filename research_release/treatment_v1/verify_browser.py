"""Exercise the live Phase 10 candidate with synthetic MRI and case fixtures."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Thread


ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from research_release.treatment_v1 import launch


def verify(output):
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node.js is required for browser checks.")
    loaded, recommender = launch.load_candidate()
    guard, model, runtime, _, policy, _ = loaded
    sys.path.insert(0, str(launch.frozen.HERE))
    from verify_browser import write_examples

    examples = output / "examples"
    write_examples(examples)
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
    with launch.create_server(loaded, recommender, 0) as listener:
        serving = Thread(target=listener.serve_forever, daemon=True)
        serving.start()
        env = {**os.environ, "MRI_APP_URL": f"http://127.0.0.1:{listener.server_port}"}
        checks = (
            (launch.frozen.HERE / "verify_final_browser.cjs", output),
            (tests / "verify_mri_workflow.cjs", examples / "synthetic-eight-panels.png",
             first, examples / "synthetic-b.jpg", output / "workflow.json"),
            (tests / "verify_medicine_browser.cjs", first, output / "medicine.json", reference),
            (launch.HERE / "tests/verify_browser.cjs", output),
        )
        try:
            for command in checks:
                subprocess.run([node, *map(str, command)], env=env, check=True, timeout=180)
        finally:
            listener.shutdown()
            serving.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output.resolve())
