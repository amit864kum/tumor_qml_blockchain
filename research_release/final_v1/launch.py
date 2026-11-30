"""Versioned final-year MRI research application. Serve on loopback only."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD_ID = "mri-final-research-v1"
DEFAULT_PORT = 8510
NOTICE = "Research Use Only — Not for Clinical Diagnosis"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def release_files():
    release = json.loads((HERE / "release.json").read_text(encoding="utf-8"))
    if release["build"] != BUILD_ID:
        raise RuntimeError("Unexpected final research release manifest.")
    return release["files_sha256"]


def verify_files(files):
    for relative, expected in files.items():
        source = ROOT / relative
        if not source.is_file() or digest(source) != expected:
            raise RuntimeError(f"Missing or changed final research dependency: {relative}")


def load_release():
    verify_files(release_files())
    experiments = ROOT / "experiments"
    sys.path.insert(0, str(experiments))
    import launch_mri_input_staging_v1 as staging

    if Path(staging.__file__).resolve() != experiments / "launch_mri_input_staging_v1.py":
        raise RuntimeError("Unexpected working source for the Phase 3 launcher.")
    guard, model, status, medicine, policy, areas = staging.load_staging()
    status = {**status, "app_release": BUILD_ID, "guard_build": status["app_release"],
              "launcher_path": str(Path(__file__).resolve()),
              "temperature": policy["temperature"], "threshold": policy["threshold"]}
    return guard, model, status, medicine, policy, areas


def create_server(guard, model, status, medicine, policy, areas, port):
    asset = Path(status["frozen_module_path"]).with_name("mri_app.html")
    page = asset.read_bytes()
    anchor = b"<header>"
    if page.count(anchor) != 1:
        raise RuntimeError("The verified application page header differs from the release template.")
    banner = (
        f"<header>\n      <p><strong>{NOTICE}</strong></p>"
        f'\n      <p class="detail">{BUILD_ID} · Phase 3 upload checks active. '
        "Use synthetic or permitted research images. Passing these checks does not verify MRI "
        "modality, anatomy, acquisition, or clinical suitability.</p>"
    ).encode("utf-8")
    page = page.replace(anchor, banner, 1)
    http = guard.create_server(model, status, port, medicine, policy=policy, area_model=areas)

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            if self.valid_host() and urlsplit(self.path).path == "/":
                self.send_content(200, "text/html; charset=utf-8", page)
            else:
                super().do_GET()

    http.RequestHandlerClass = Handler
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    loaded = load_release()
    print(json.dumps(loaded[2]), flush=True)
    if not args.verify_only:
        with create_server(*loaded, args.port) as http:
            print(f"Final research application: http://127.0.0.1:{http.server_port}/", flush=True)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
