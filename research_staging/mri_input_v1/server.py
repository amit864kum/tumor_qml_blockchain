"""Loopback-only MRI staging routes with guarded prediction and crop review."""

import base64
import json
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch

from tfbi_hqml import mri_app as frozen

from .input_quality import InputRejected, open_checked_upload, validate_pixels, validate_slice


BUILD_ID = "mri-input-staging-v1"
UPLOAD_ROUTES = {"/predict", "/montage/inspect", "/montage/extract"}


def predict_slice(model, content, *, policy, area_model=None):
    qualified = validate_slice(content).unsqueeze(0)

    def guarded_forward(batch):
        if not torch.equal(batch, qualified):
            raise InputRejected("preprocessing_mismatch", "The validated slice changed during preparation. Review the input before retrying.", review=True)
        return model(batch)

    result = frozen.predict(guarded_forward, content, area_model, brain_approved=False, policy=policy)
    if result["abstained"]:
        result["area"] = {"reason": "Experimental outline withheld because the classifier abstained."}
    return result


def inspect_montage(content):
    with open_checked_upload(content) as source:
        validate_pixels(source)
    return frozen.inspect_montage(content)


def extract_panels(content, source_sha256, boxes):
    with open_checked_upload(content) as source:
        validate_pixels(source)
    result = frozen.extract_panels(content, source_sha256, boxes)
    for panel in result["panels"]:
        if "error" in panel:
            panel.update(state="INPUT_REJECTED", error_code="file_too_large")
            continue
        try:
            validate_slice(base64.b64decode(panel["png"]))
        except InputRejected as exc:
            panel.pop("png")
            panel.pop("sha256")
            panel.update(exc.payload())
    return result


def create_server(model, runtime, port, medicine_source, *, policy, area_model=None):
    asset_dir = Path(frozen.__file__).parent
    page = (asset_dir / "mri_app.html").read_bytes()
    anchor = b"<header>"
    if page.count(anchor) != 1:
        raise RuntimeError("The frozen page header differs from the staging template.")
    notice = (
        "<header>\n      <p><strong>RESEARCH ONLY — NOT FOR CLINICAL DIAGNOSIS</strong></p>"
        f"\n      <p class=\"detail\">{BUILD_ID}. Review the source before upload. Passing the basic "
        "input checks does not verify MRI modality, anatomy, acquisition, or clinical suitability.</p>"
    ).encode("utf-8")
    page = page.replace(anchor, notice, 1)
    workflow = (asset_dir / "mri_workflow.js").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        timeout = 20

        def send_content(self, status, media_type, content):
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, payload):
            self.send_content(status, "application/json", json.dumps(payload, allow_nan=False).encode())

        def valid_host(self):
            port = self.server.server_port
            return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self):
            if not self.valid_host():
                self.send_json(404, {"error": "Page not found."})
                return
            path = urlsplit(self.path)
            if path.path == "/":
                self.send_content(200, "text/html; charset=utf-8", page)
            elif path.path == "/mri_workflow.js":
                self.send_content(200, "text/javascript; charset=utf-8", workflow)
            elif path.path == "/status":
                self.send_json(200, runtime)
            elif path.path == "/medicine":
                params = parse_qs(path.query, keep_blank_values=True)
                diagnosis = params.get("diagnosis", [""])
                request = params.get("request", ["overview"])
                confirmed = params.get("confirmed") == ["true"] and len(diagnosis) == len(request) == 1
                result = frozen.medicine_reference(diagnosis[0], clinician_confirmed=confirmed,
                                                   request=request[0], source_path=medicine_source)
                self.send_json(200, result)
            else:
                self.send_json(404, {"error": "Page not found."})

        def upload_content(self):
            if self.headers.get("Content-Type") != "application/octet-stream":
                raise InputRejected("unsupported_upload_type", "Upload the JPEG or PNG using the application page.", http_status=415)
            try:
                length, = self.headers.get_all("Content-Length", [])
                length = int(length)
            except ValueError as exc:
                raise InputRejected("invalid_upload_length", "The upload size is missing or invalid. Select the file again.", http_status=400) from exc
            if length <= 0:
                raise InputRejected("empty_upload", "Select a nonempty JPEG or PNG.", http_status=400)
            if length > frozen.MAX_UPLOAD:
                raise InputRejected("file_too_large", "Choose a JPEG or PNG up to 8 MiB.", http_status=413)
            try:
                content = self.rfile.read(length)
            except TimeoutError as exc:
                raise InputRejected("upload_timeout", "The image upload timed out. Try again.", http_status=408) from exc
            if len(content) != length:
                raise InputRejected("incomplete_upload", "The image upload did not finish. Send the original file again.", http_status=400)
            return content

        def do_POST(self):
            path = urlsplit(self.path)
            if not self.valid_host() or path.path not in UPLOAD_ROUTES:
                self.send_json(404, {"error": "Page not found."})
                return
            try:
                content = self.upload_content()
                if path.path == "/montage/inspect":
                    result = inspect_montage(content)
                elif path.path == "/montage/extract":
                    params = parse_qs(path.query)
                    bounds = params.get("bounds", [""])[0]
                    if len(bounds) > 2048:
                        raise ValueError("Panel boundaries exceed the review limit.")
                    try:
                        boxes = json.loads(bounds)
                    except (ValueError, RecursionError) as exc:
                        raise ValueError("Confirm valid panel boundaries first.") from exc
                    result = extract_panels(content, params.get("source", [""])[0], boxes)
                else:
                    prediction = predict_slice(model, content, policy=policy, area_model=area_model)
                    result = {**runtime, **prediction, "input_sha256": sha256(content).hexdigest()}
            except InputRejected as exc:
                self.send_json(exc.http_status, exc.payload())
                return
            except ValueError as exc:
                # Keep non-input inference failures distinct from a rejected upload.
                if path.path == "/predict":
                    self.send_json(500, {"state": "PREDICTION_UNAVAILABLE", "error_code": "prediction_failed", "error": "A usable prediction could not be produced."})
                else:
                    error = InputRejected("invalid_panel_review", str(exc), http_status=400)
                    self.send_json(error.http_status, error.payload())
                return
            self.send_json(200, result)

        def log_request(self, code="-", size="-"):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)
