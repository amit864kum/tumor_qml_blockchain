"""Serve the local MRI research application."""

import argparse
import io
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch
from PIL import Image

from tfbi_hqml.calibration import apply_record
from tfbi_hqml.clinical_information import medicine_reference
from tfbi_hqml.data import CLASS_IDS, _read_manifest, prepare_slice
from tfbi_hqml.research_io import digest, load_selected_model
from tfbi_hqml import segmentation


DEFAULT_CHECKPOINT = Path("experiments/runs/resnet50_M8_seed53/best.pt")
DEFAULT_POLICY = Path(__file__).with_name("mri_app_policy.json")
MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 4096 * 4096


def load_area_model(directory, manifest):
    checkpoint = directory / "tumor_segmenter.pt"
    if not checkpoint.is_file():
        return None, False
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["schema_version"] != 1 or state["manifest_sha256"] != digest(manifest):
        raise ValueError("Segmenter does not match the study manifest")
    model = segmentation.TumorSegmenter()
    model.load_state_dict(state["model_state_dict"])
    report = directory / "brain_validation.json"
    approval = directory / "brain_approval.json"
    approved = False
    if report.is_file() and approval.is_file():
        review = json.loads(approval.read_text(encoding="utf-8"))
        evidence = json.loads(report.read_text(encoding="utf-8"))
        approved = (
            review.get("status") in {"APPROVED_FOR_RESEARCH_USE", "APPROVED_FOR_RESEARCH_DEMO"}
            and bool(review.get("reviewer", "").strip())
            and bool(review.get("qualification", "").strip())
            and review.get("report_sha256") == digest(report)
            and evidence.get("manifest_sha256") == state["manifest_sha256"]
            and evidence.get("checkpoint_sha256") == digest(checkpoint)
            and evidence.get("method_sha256") == digest(segmentation.__file__)
            and set(evidence.get("summary", {})) == {"ax", "co", "sa"}
            and all(plane["estimates"] > 0 for plane in evidence["summary"].values())
        )
    return model.eval(), approved


def load_score_policy(path, run_id, checkpoint, selection, manifest):
    record = json.loads(path.read_text(encoding="utf-8"))
    authorization = json.loads(selection.read_text(encoding="utf-8"))
    records, manifest_sha256 = _read_manifest(manifest)
    identity = {"run_id": run_id, "checkpoint_sha256": digest(checkpoint),
                "config_sha256": authorization["config_sha256"], "manifest_sha256": manifest_sha256}
    apply_record(record, [[0.0] * len(CLASS_IDS)], identity, records)
    rule = record["abstention"]
    samples = sum(row["final_split"] == "validation" for row in records)
    accepted = rule["validation_accepted"]
    if (record["fit_samples"] != samples or type(accepted) is not int or not 0 <= accepted <= samples
            or (rule["accept_none"] and accepted != 0)):
        raise ValueError("Calibration counts differ from the frozen validation cohort or rule")
    return {
        "temperature": record["temperature"],
        "threshold": None if rule["accept_none"] else rule["threshold"],
        "validation_samples": samples,
        "validation_abstained": samples - accepted,
        "historical_test": record.get("historical_test") if path == DEFAULT_POLICY else None,
    }


def predict(model, content, area_model=None, brain_approved=False, *, policy=None):
    try:
        with Image.open(io.BytesIO(content), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > MAX_PIXELS or getattr(source, "n_frames", 1) != 1:
                raise ValueError("Use a single MRI slice with at most 16 megapixels.")
            image, offset, size = prepare_slice(source)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Upload a readable JPEG or PNG MRI slice.") from exc
    temperature = policy["temperature"] if policy else 1.0
    threshold = policy["threshold"] if policy else None
    with torch.inference_mode():
        logits = model(image.unsqueeze(0)).double()
        values = (logits / temperature).softmax(dim=1)[0].tolist()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("The model could not produce usable scores for this upload.")
    scores = dict(zip(CLASS_IDS, values, strict=True))
    abstained = threshold is None or max(values) < threshold
    area = {"reason": "Area estimate withheld. A reviewed brain outline is required."}
    if max(scores, key=scores.get) == "no_tumor":
        area = {"reason": "Area estimate withheld because the top model class is no tumor."}
    elif area_model is None:
        area = {"reason": "The tumor segmentation checkpoint is unavailable."}
    else:
        gray, tumor, brain = segmentation.slice_outlines(
            area_model, image, offset, size, extract_brain=brain_approved and not abstained)
        if brain is not None:
            percentage = segmentation.area_percentage(tumor, brain)
            area = ({"percentage": percentage} if percentage is not None
                    else {"reason": "Area estimate withheld because the outlines failed consistency checks."})
        elif brain_approved:
            area = {"reason": "Area estimate withheld because the classifier abstained."}
        if tumor.any():
            area.update(overlay=segmentation.outline_preview(gray, tumor, brain), has_brain=brain is not None)
    return {"scores": scores, "abstained": abstained,
            "score_threshold": threshold, "calibrated": policy is not None,
            "evaluation": {
                key: policy[key] for key in ("validation_samples", "validation_abstained", "historical_test")
                if key in policy
            } if policy else {}, "area": area}


def serve(model, run_id, port, medicine_source, area_model=None, brain_approved=False, *, policy=None):
    page = Path(__file__).with_name("mri_app.html").read_bytes()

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
            elif path.path == "/medicine":
                params = parse_qs(path.query, keep_blank_values=True)
                diagnosis = params.get("diagnosis", [""])[0]
                request = params.get("request", ["overview"])[0]
                result = medicine_reference(diagnosis, request=request, source_path=medicine_source)
                self.send_json(200, result)
            else:
                self.send_json(404, {"error": "Page not found."})

        def do_POST(self):
            if not self.valid_host() or self.path != "/predict":
                self.send_json(404, {"error": "Page not found."})
                return
            if self.headers.get("Content-Type") != "application/octet-stream":
                self.send_json(415, {"error": "Upload the image using the application page."})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = 0
            if not 0 < length <= MAX_UPLOAD:
                self.send_json(400, {"error": "Choose an image up to 8 MiB."})
                return
            try:
                content = self.rfile.read(length)
            except TimeoutError:
                self.send_json(408, {"error": "The image upload timed out."})
                return
            if len(content) != length:
                self.send_json(400, {"error": "The image upload did not finish."})
                return
            try:
                prediction = predict(model, content, area_model, brain_approved, policy=policy)
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})
                return
            self.send_json(200, {"run_id": run_id, **prediction})

        def log_request(self, code="-", size="-"):
            # Keep upload and diagnosis activity out of terminal logs.
            pass

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"MRI application: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd(),
                        help="Project directory containing data and saved checkpoints")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--calibration", type=Path,
                        help="Validation-fitted calibration for the selected checkpoint")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    root = args.project_dir.resolve()
    manifest = root / "data/splits/brisc_grouped_v3_e02_masks.csv"
    selection = root / "data/manifests/test_selection_record.json"
    checkpoint = root / args.checkpoint
    medicine_source = root / "data/clinical_knowledge_base/medicine_reference.json"
    for required in (manifest, selection, checkpoint, medicine_source):
        if not required.is_file():
            parser.error(f"Required application file is missing: {required}")
    torch.set_num_threads(2)
    model, run_id = load_selected_model(checkpoint, selection, manifest)
    policy_path = (root / args.calibration if args.calibration else
                   DEFAULT_POLICY if run_id == DEFAULT_CHECKPOINT.parent.name else None)
    if policy_path is not None:
        for required in (policy_path, manifest.with_suffix(".csv.sha256")):
            if not required.is_file():
                parser.error(f"Required calibration file is missing: {required}")
    policy = load_score_policy(policy_path, run_id, checkpoint, selection, manifest) if policy_path else None
    area_model, brain_approved = load_area_model(root / "data/slice_segmentation", manifest)
    try:
        serve(model, run_id, args.port, medicine_source, area_model, brain_approved, policy=policy)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
