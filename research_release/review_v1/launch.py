"""Run the fictional-case review staging build on loopback."""

import argparse
from http.cookies import CookieError, SimpleCookie
import json
from pathlib import Path
import secrets
import sqlite3
import sys
from time import monotonic
from urllib.parse import parse_qs, urlsplit


ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from research_release.review_v1.workflow import ReviewWorkspace, WorkflowError
from research_release.treatment_v1 import launch as phase10


HERE = Path(__file__).resolve().parent
BUILD = "mri-phase11-review-v1"
PREFIX = "/review-workspace"
COOKIE = "fictional_review_session"
SESSION_SECONDS = 45 * 60


class DemoSessions:
    """Per-process codes and sessions for the fixed fictional roles."""

    def __init__(self, actor_ids, clock=monotonic):
        self.codes = {name: secrets.token_urlsafe(24) for name in actor_ids}
        self.sessions = {}
        self.clock = clock

    def login(self, name, code):
        if type(name) is not str or type(code) is not str:
            raise WorkflowError("Use a fictional actor and its current console code.", 401)
        expected = self.codes.get(name)
        if expected is None or not secrets.compare_digest(code.encode("utf-8"), expected.encode("ascii")):
            raise WorkflowError("Use a fictional actor and its current console code.", 401)
        self.sessions.pop(name, None)
        token = secrets.token_urlsafe(32)
        self.sessions[name] = (token, self.clock() + SESSION_SECONDS)
        return token

    def actor(self, cookie):
        try:
            parsed = SimpleCookie(cookie)
            token = parsed[COOKIE].value
        except (CookieError, KeyError):
            raise WorkflowError("Sign in with a fictional role.", 401) from None
        now = self.clock()
        for name, (expected, expiry) in self.sessions.items():
            if now < expiry and secrets.compare_digest(expected.encode(), token.encode()):
                return name
        raise WorkflowError("The fictional session is invalid or expired.", 401)


def load_release():
    manifest = json.loads((HERE / "release.json").read_text(encoding="utf-8"))
    if manifest["build"] != BUILD:
        raise RuntimeError("Unexpected Phase 11 release ID.")
    phase10.frozen.verify_files(manifest["files_sha256"])
    return phase10.load_candidate()


def create_server(loaded, workspace, sessions, port):
    guard, model, status, medicine, policy, areas = loaded
    runtime = {**status, "review_build": BUILD, "review_mode": "bundled_fictional_cases", **workspace.versions}
    app = phase10.create_server((guard, model, runtime, medicine, policy, areas), workspace.recommender, port)
    page = (HERE / "page.html").read_bytes()
    script = (HERE / "page.js").read_bytes()
    link = b'<p><a href="/review-workspace">Fictional Clinician Review Workspace</a></p>'

    class Handler(app.RequestHandlerClass):
        cookie_header = None

        def send_content(self, status, media_type, content):
            path = urlsplit(self.path).path
            if status == 200 and media_type.startswith("text/html") and path == "/":
                content = content.replace(b"</header>", link + b"</header>", 1)
            super().send_content(status, media_type, content)

        def end_headers(self):
            if self.cookie_header:
                self.send_header("Set-Cookie", self.cookie_header)
            if urlsplit(self.path).path.startswith(PREFIX):
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy",
                                 "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; "
                                 "connect-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'")
                self.send_header("Referrer-Policy", "no-referrer")
            super().end_headers()

        def current_actor(self):
            return sessions.actor(self.headers.get("Cookie", ""))

        def handle_error(self, error):
            if isinstance(error, WorkflowError):
                self.send_json(error.status, {"error": str(error)})
            elif isinstance(error, sqlite3.Error):
                self.send_json(503, {"error": "The fictional audit store is unavailable."})
            else:
                self.send_json(400, {"error": "Use the structured fictional-case form."})

        def do_GET(self):
            path = urlsplit(self.path)
            if not (path.path == PREFIX or path.path.startswith(PREFIX + "/")):
                super().do_GET()
                return
            if not self.valid_host():
                self.send_json(404, {"error": "Page not found."})
                return
            try:
                if path.path == PREFIX and not path.query:
                    self.send_content(200, "text/html; charset=utf-8", page)
                elif path.path == PREFIX + "/page.js" and not path.query:
                    self.send_content(200, "text/javascript; charset=utf-8", script)
                elif path.path == PREFIX + "/catalog" and not path.query:
                    self.send_json(200, workspace.catalog(self.current_actor()))
                elif path.path == PREFIX + "/case":
                    params = parse_qs(path.query, keep_blank_values=True, max_num_fields=1, strict_parsing=True)
                    if set(params) != {"case_id"} or len(params["case_id"]) != 1:
                        raise WorkflowError("Choose one bundled fictional case.")
                    self.send_json(200, workspace.view(self.current_actor(), params["case_id"][0]))
                else:
                    self.send_json(404, {"error": "Page not found."})
            except (WorkflowError, sqlite3.Error, ValueError) as error:
                self.handle_error(error)

        def read_fields(self, keys):
            if self.headers.get("Content-Type") != "application/json":
                raise WorkflowError("Use the structured fictional-case form.", 415)
            lengths = self.headers.get_all("Content-Length", [])
            if (len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal()
                    or len(lengths[0]) > 3 or not 1 <= int(lengths[0]) <= 768):
                raise WorkflowError("Invalid fictional request size.")
            length = int(lengths[0])
            body = self.rfile.read(length)
            if len(body) != length:
                raise WorkflowError("Incomplete fictional request.")
            data = json.loads(body.decode("utf-8"), object_pairs_hook=phase10.unique_json_keys)
            if type(data) is not dict or set(data) != keys:
                raise WorkflowError("Only the expected fictional request fields are accepted.")
            return data

        def do_POST(self):
            path = urlsplit(self.path)
            if not path.path.startswith(PREFIX + "/"):
                super().do_POST()
                return
            self.close_connection = True
            operation = path.path.removeprefix(PREFIX + "/")
            if not self.valid_host() or path.query or operation not in {"login", "logout", "assess", "decision"}:
                self.send_json(404, {"error": "Page not found."})
                return
            if self.headers.get("Origin") != f"http://{self.headers['Host']}":
                self.send_json(403, {"error": "Submit from the local workspace page."})
                return
            try:
                if operation == "login":
                    data = self.read_fields({"actor_id", "code"})
                    token = sessions.login(data["actor_id"], data["code"])
                    self.cookie_header = f"{COOKIE}={token}; Path={PREFIX}; HttpOnly; SameSite=Strict; Max-Age={SESSION_SECONDS}"
                    result = workspace.catalog(data["actor_id"])
                else:
                    actor = self.current_actor()
                    if operation == "logout":
                        self.read_fields(set())
                        sessions.sessions.pop(actor, None)
                        self.cookie_header = f"{COOKIE}=; Path={PREFIX}; HttpOnly; SameSite=Strict; Max-Age=0"
                        result = {"signed_out": True}
                    elif operation == "assess":
                        data = self.read_fields({"case_id", "step", "confirm"})
                        result = workspace.preview(actor, data["case_id"], data["step"], data["confirm"])
                    else:
                        data = self.read_fields({"case_id", "step", "action", "reason", "fields"})
                        if type(data["action"]) is not str or data["action"] not in workspace.config["reasons"]:
                            raise WorkflowError("Choose a supported fictional review action.")
                        result = workspace.record(actor, **data)
                self.send_json(200, result)
            except TimeoutError:
                self.send_json(408, {"error": "The fictional request timed out."})
            except (WorkflowError, sqlite3.Error, ValueError, RecursionError) as error:
                self.handle_error(error)

    app.RequestHandlerClass = Handler
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8512)
    parser.add_argument("--audit-db", type=Path, default=ROOT / "output/phase11_state/reviews-v1.sqlite3")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    loaded, recommender = load_release()
    print(json.dumps({**loaded[2], "review_build": BUILD, "review_mode": "bundled_fictional_cases"}), flush=True)
    if args.verify_only:
        return
    workspace = ReviewWorkspace(recommender, args.audit_db)
    sessions = DemoSessions(workspace.config["actors"])
    with create_server(loaded, workspace, sessions, args.port) as server:
        print(f"Fictional review staging: http://127.0.0.1:{server.server_port}{PREFIX}", flush=True)
        print("Use the running terminal's fictional role codes. Restart to rotate them.", flush=True)
        for actor, code in sessions.codes.items():
            print(f"  {actor}: {code}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
