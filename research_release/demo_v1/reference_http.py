"""Loopback educational reference routes shared by full and reference-only launches."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
PAGE = "/tumor-reference"
LINK = b'<p><a href="/tumor-reference">Tumor catalog and treatment reference</a></p>'
DIAGNOSIS_FIELD = b'<label for="diagnosis">'
TREATMENT_LINK = (b'<p><a href="/tumor-reference">Treatment options for clinician review</a>. '
                  b'Case matching uses a separate clinician-confirmed diagnosis.</p>')
MRI_LINK = b"""<script>
(() => {
  const render = window.renderPrediction;
  window.renderPrediction = (card, result) => {
    render(card, result);
    if (result.abstained) return;
    const top = Object.entries(result.scores).sort((a, b) => b[1] - a[1])[0]?.[0];
    if (!["glioma", "meningioma", "pituitary", "no_tumor"].includes(top)) return;
    const link = document.createElement("a");
    link.href = "/tumor-reference?mri_label=" + encodeURIComponent(top);
    link.textContent = "Read about this MRI label";
    card.append(link);
  };
})();
</script>"""


def attach_reference(app, reference):
    page = (HERE / "reference.html").read_bytes()
    script = (HERE / "reference.js").read_bytes()

    class Handler(app.RequestHandlerClass):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path not in {PAGE, PAGE + "/catalog", PAGE + "/page.js"}:
                super().do_GET()
            elif not self.valid_host():
                self.send_json(404, {"error": "Page not found."})
            elif path == PAGE:
                self.send_content(200, "text/html; charset=utf-8", page)
            elif path == PAGE + "/page.js":
                self.send_content(200, "text/javascript; charset=utf-8", script)
            else:
                self.send_json(200, reference.catalog())

        def do_POST(self):
            if urlsplit(self.path).path != PAGE + "/match":
                super().do_POST()
                return
            self.close_connection = True
            if not self.valid_host():
                self.send_json(404, {"error": "Page not found."})
                return
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{self.headers['Host']}":
                self.send_json(403, {"error": "Submit from the local reference page."})
                return
            if self.headers.get("Content-Type") != "application/json":
                self.send_json(415, {"error": "Expected structured JSON."})
                return
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal() or len(lengths[0]) > 4:
                self.send_json(400, {"error": "Invalid request size."})
                return
            size = int(lengths[0])
            if not 1 <= size <= 4096:
                self.send_json(413, {"error": "The fictional context is too large."})
                return
            try:
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("Incomplete fictional context.")
                self.send_json(200, reference.match(json.loads(body.decode("utf-8"), object_pairs_hook=unique_fields)))
            except TimeoutError:
                self.send_json(408, {"error": "The request timed out."})
            except (ValueError, RecursionError) as exc:
                self.send_json(400, {"error": str(exc)})

        def send_content(self, status, media_type, content):
            if status == 200 and media_type.startswith("text/html") and urlsplit(self.path).path == "/":
                content = content.replace(b"</header>", LINK + b"</header>", 1)
                content = content.replace(DIAGNOSIS_FIELD, TREATMENT_LINK + DIAGNOSIS_FIELD, 1)
                content = content.replace(b"</body>", MRI_LINK + b"</body>", 1)
            super().send_content(status, media_type, content)

    app.RequestHandlerClass = Handler
    return app


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate context field.")
    return fields


def reference_only_server(reference, port):
    class Handler(BaseHTTPRequestHandler):
        timeout = 20

        def valid_host(self):
            port = self.server.server_port
            return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def send_content(self, status, media_type, content):
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, payload):
            self.send_content(status, "application/json", json.dumps(payload).encode())

        def do_GET(self):
            path = urlsplit(self.path).path
            if not self.valid_host() or path not in {"/", "/status"}:
                self.send_json(404, {"error": "Page not found."})
            elif path == "/status":
                self.send_json(200, {"prediction_available": False})
            else:
                self.send_content(200, "text/html; charset=utf-8",
                                  b'<!doctype html><html lang="en"><meta charset="utf-8">'
                                  b'<title>Brain MRI research demo</title><header><h1>Brain MRI research demo</h1>'
                                  b'</header><main><p>Prediction unavailable.</p></main></html>')

        def do_POST(self):
            self.close_connection = True
            if self.valid_host() and urlsplit(self.path).path == "/predict":
                self.send_json(503, {"state": "PREDICTION_UNAVAILABLE", "error": "Prediction unavailable."})
            else:
                self.send_json(404, {"error": "Page not found."})

    return attach_reference(HTTPServer(("127.0.0.1", port), Handler), reference)
