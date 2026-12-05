"""Screen development images against protected BRISC and BDNeuro records."""

from hashlib import sha256
from io import BytesIO

from PIL import Image


def protected_development_groups(manifest, protected_external, data_root):
    """Use the same pixel-hash format within each comparison."""
    protected_external = tuple(protected_external)
    held_brisc = [row for row in manifest if row["final_split"] == "test"]
    protected_files = {row["file_sha256"] for row in (*held_brisc, *protected_external)}
    brisc_pixels = {row["decoded_pixel_sha256"] for row in held_brisc}
    external_pixels = {row["pixel_sha256"] for row in protected_external}
    blocked = {
        row["leakage_group_id"]
        for row in manifest
        if row["file_sha256"] in protected_files or row["decoded_pixel_sha256"] in brisc_pixels
    }
    data_root = data_root.resolve()
    for row in manifest:
        group = row["leakage_group_id"]
        if row["final_split"] not in ("train", "validation") or group in blocked:
            continue
        path = (data_root / row["relative_path"]).resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"Development image escapes its dataset root: {row['relative_path']}")
        content = path.read_bytes()
        if sha256(content).hexdigest() != row["file_sha256"]:
            raise ValueError(f"Development image differs from the manifest: {path}")
        with Image.open(BytesIO(content)) as source:
            gray = source.convert("L")
            # The BDNeuro audit stores dimensions followed by grayscale bytes.
            fingerprint = sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
        if fingerprint in external_pixels:
            blocked.add(group)
    return blocked
