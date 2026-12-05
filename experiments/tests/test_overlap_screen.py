"""Regression for cross-source pixel hashes with different encodings."""

from hashlib import sha256
from io import BytesIO

from PIL import Image, PngImagePlugin

from experiments.dataset_audit.overlap_screen import protected_development_groups


def test_detects_identical_grayscale_pixels_when_file_hashes_differ(tmp_path):
    first = Image.new("L", (4, 3), 25)
    expected_path = tmp_path / "development.png"
    first.save(expected_path)
    tagged = BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("source", "re-export")
    first.save(tagged, format="PNG", pnginfo=metadata)

    pixel_input = first.tobytes()
    stored_brisc = sha256((str(first.size) + ":").encode() + pixel_input).hexdigest()
    stored_external = sha256(str(first.size).encode() + pixel_input).hexdigest()
    file_hash = sha256(expected_path.read_bytes()).hexdigest()
    protected_hash = sha256(tagged.getvalue()).hexdigest()
    assert file_hash != protected_hash and stored_brisc != stored_external
    manifest = [
        {"relative_path": "development.png", "final_split": "train", "leakage_group_id": "related",
         "file_sha256": file_hash, "decoded_pixel_sha256": stored_brisc},
        {"relative_path": "unavailable-test.png", "final_split": "test", "leakage_group_id": "held",
         "file_sha256": "held-file", "decoded_pixel_sha256": "held-pixels"},
    ]
    protected = [{"file_sha256": protected_hash, "pixel_sha256": stored_external}]
    assert protected_development_groups(manifest, protected, tmp_path) == {"related", "held"}
