"""Run the separate synthetic treatment-options candidate on loopback."""

import argparse
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from research_release.final_v1 import launch as frozen
from research_release.treatment_v1 import engine


HERE = Path(__file__).resolve().parent
BUILD_ID = "mri-phase10-treatment-v1"
TREATMENT_PAGE = "/treatment-options"
CASES_ROUTE = TREATMENT_PAGE + "/cases"
JS_ROUTE = TREATMENT_PAGE + "/page.js"


def load_candidate():
    manifest = json.loads((HERE / "release.json").read_text(encoding="utf-8"))
    if manifest["build"] != BUILD_ID:
        raise RuntimeError("Unexpected Phase 10 release manifest.")
    frozen.verify_files(manifest["files_sha256"])
    return frozen.load_release(), engine.load_recommender()


def unique_json_keys(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON key.")
    return fields


def create_server(loaded, recommender, port):
    guard, model, status, medicine, policy, areas = loaded
    runtime = {**status, "treatment_build": BUILD_ID, "treatment_mode": "bundled_fictional_cases",
               "treatment_rules_version": recommender.version}
    app = frozen.create_server(guard, model, runtime, medicine, policy, areas, port)
    page = (HERE / "page.html").read_bytes()
    script = (HERE / "page.js").read_bytes()
    link = (
        b'<p><a href="/treatment-options">Research Treatment-Options Recommender</a>'
        b' &middot; Bundled fictional cases</p>'
    )

    class Handler(app.RequestHandlerClass):
        def do_GET(self):
            path = urlsplit(self.path)
            if path.path not in {TREATMENT_PAGE, CASES_ROUTE, JS_ROUTE}:
                super().do_GET()
                return
            if not self.valid_host() or path.query:
                self.send_json(404, {"error": "Page not found."})
            elif path.path == TREATMENT_PAGE:
                self.send_content(200, "text/html; charset=utf-8", page)
            elif path.path == JS_ROUTE:
                self.send_content(200, "text/javascript; charset=utf-8", script)
            else:
                self.send_json(200, recommender.catalog())

        def send_content(self, status, media_type, content):
            if status == 200 and media_type.startswith("text/html") and urlsplit(self.path).path == "/":
                content = content.replace(b"</header>", link + b"</header>", 1)
            super().send_content(status, media_type, content)

        def do_POST(self):
            path = urlsplit(self.path)
            if path.path != TREATMENT_PAGE:
                super().do_POST()
                return
            self.close_connection = True
            if not self.valid_host() or path.query:
                self.send_json(404, {"error": "Page not found."})
                return
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{self.headers['Host']}":
                self.send_json(403, {"error": "Submit from the local research page."})
                return
            if self.headers.get("Content-Type") != "application/json":
                self.send_json(415, {"error": "Select a bundled fictional case from the research page."})
                return
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal() or len(lengths[0]) > 3:
                self.send_json(400, {"error": "Invalid fictional-case request size."})
                return
            length = int(lengths[0])
            if not 1 <= length <= 256:
                self.send_json(400, {"error": "Invalid fictional-case request size."})
                return
            try:
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("Incomplete request.")
                request = json.loads(body.decode("utf-8"), object_pairs_hook=unique_json_keys)
                if (not isinstance(request, dict) or set(request) != {"case_id", "independent_confirmation"}
                        or type(request["independent_confirmation"]) is not bool):
                    raise ValueError("Unexpected request fields.")
                result = recommender.evaluate(request["case_id"], request["independent_confirmation"])
            except TimeoutError:
                self.send_json(408, {"error": "Fictional-case request timed out."})
                return
            except (ValueError, RecursionError):
                self.send_json(400, {"error": "Only a bundled fictional case ID and confirmation are accepted."})
                return
            self.send_json(200, result)

    app.RequestHandlerClass = Handler
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8511)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    loaded, recommender = load_candidate()
    print(json.dumps({**loaded[2], "treatment_build": BUILD_ID,
                      "treatment_mode": "bundled_fictional_cases",
                      "treatment_rules_version": recommender.version}), flush=True)
    if not args.verify_only:
        with create_server(loaded, recommender, args.port) as app:
            print(f"Phase 10 research candidate: http://127.0.0.1:{app.server_port}/", flush=True)
            try:
                app.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
