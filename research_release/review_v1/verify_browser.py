"""Exercise the staged build and its inherited workflows in Chrome."""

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
from research_release.review_v1 import launch
from research_release.review_v1.workflow import ReviewWorkspace


def verify(output):
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node.js is required for browser checks.")
    loaded, recommender = launch.load_release()
    guard, model, runtime, _, policy, _ = loaded
    frozen = launch.phase10.frozen
    sys.path.insert(0, str(frozen.HERE))
    from verify_browser import write_examples

    examples = output / "examples"
    write_examples(examples)
    workspace = ReviewWorkspace(recommender, output / "fictional-test-audit.sqlite3")
    sessions = launch.DemoSessions(workspace.config["actors"])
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
    with launch.create_server(loaded, workspace, sessions, 0) as listener:
        thread = Thread(target=listener.serve_forever, daemon=True)
        thread.start()
        env = {**os.environ, "MRI_APP_URL": f"http://127.0.0.1:{listener.server_port}"}
        checks = (
            (frozen.HERE / "verify_final_browser.cjs", output),
            (tests / "verify_mri_workflow.cjs", examples / "synthetic-eight-panels.png",
             first, examples / "synthetic-b.jpg", output / "workflow.json"),
            (tests / "verify_medicine_browser.cjs", first, output / "medicine.json", reference),
            (launch.phase10.HERE / "tests/verify_browser.cjs", output),
            (launch.HERE / "tests/verify_browser.cjs", output),
        )
        try:
            for command in checks:
                settings = env
                if command[0] == launch.HERE / "tests/verify_browser.cjs":
                    settings = {**env, "PHASE11_ROLE_CODES": json.dumps(sessions.codes)}
                subprocess.run([node, *map(str, command)], env=settings, check=True, timeout=180)
        finally:
            listener.shutdown()
            thread.join()
    persistence = ReviewWorkspace(recommender, workspace.audit_path).view("demo-observer", "gbm-missing-mgmt")
    if [event["action"] for event in persistence["history"]] != ["review", "reject", "amend", "review", "approve"]:
        raise RuntimeError("The audited workflow did not survive reopening.")
    print("SQLite retained the verified fictional audit history after reopening.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output.resolve())
