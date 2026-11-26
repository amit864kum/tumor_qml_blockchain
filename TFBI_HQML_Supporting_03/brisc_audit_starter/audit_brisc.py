#!/usr/bin/env python3
"""BRISC 2025: provenance-aware image/mask inventory and provisional leakage audit.

Research starter (not clinical software). It never edits source MRI or mask files.
All groups/splits are PROVISIONAL until image-pair review and patient provenance audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from skimage.metrics import structural_similarity as ssim
from scipy.fftpack import dct

LABELS = ["glioma", "meningioma", "pituitary", "no_tumor"]
EXPECTED = {"glioma": 1401, "meningioma": 1635, "pituitary": 1757, "no_tumor": 1207}
FILENAME_PATTERN = re.compile(r"^brisc2025_(train|test)_(\d+)_(gl|me|pi|no|nt)_(ax|co|sa)_(t\d+)$", re.I)
CODE_LABEL = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no_tumor", "nt": "no_tumor"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_thumb(path: Path, n=128) -> tuple[np.ndarray, str, tuple[int, int]]:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        dimensions = img.size
        array = np.asarray(img, dtype=np.uint8)
        pixelhash = hashlib.sha256((str(dimensions)+":").encode() + array.tobytes()).hexdigest()
        # The fixed canvas normalizes size without stretching anatomical geometry.
        canvas = ImageOps.pad(img, (n, n), method=Image.Resampling.BILINEAR, color=0)
        return np.asarray(canvas, dtype=np.uint8), pixelhash, dimensions


def orientations(a: np.ndarray):
    for k in range(4):
        b = np.rot90(a, k)
        yield np.ascontiguousarray(b)
        yield np.ascontiguousarray(np.fliplr(b))


def phash_int(a: np.ndarray) -> int:
    """64-bit DCT perceptual hash compatible with the common pHash approach."""
    small = np.asarray(Image.fromarray(a).resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    freqs = dct(dct(small, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    median = np.median(freqs)
    bits = (freqs > median).ravel()
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def popcount(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class BKTree:
    """64-bit Hamming-radius lookup; more scalable than O(N²) Python comparisons."""
    def __init__(self):
        self.root = None

    def add(self, value: int, idx: int):
        if self.root is None:
            self.root = [value, [idx], {}]
            return
        node = self.root
        while True:
            d = popcount(value, node[0])
            if d == 0:
                node[1].append(idx)
                return
            if d not in node[2]:
                node[2][d] = [value, [idx], {}]
                return
            node = node[2][d]

    def search(self, query: int, radius: int):
        if self.root is None:
            return
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = popcount(query, node[0])
            if distance <= radius:
                for idx in node[1]:
                    yield idx, distance
            for k, child in node[2].items():
                if distance - radius <= k <= distance + radius:
                    stack.append(child)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float32).ravel()
    y = b.astype(np.float32).ravel()
    x -= x.mean()
    y -= y.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denom) if denom > 1e-8 else 0.0


def verify_pair(a: np.ndarray, b: np.ndarray):
    best_ncc, best_ssim = -1.0, -1.0
    best_orientation = -1
    for k, transformed in enumerate(orientations(b)):
        score = ncc(a, transformed)
        if score > best_ncc:
            best_ncc = score
            best_ssim = float(ssim(a, transformed, data_range=255))
            best_orientation = k
    return best_ncc, best_ssim, best_orientation


def discover_root(provided: Path) -> Path:
    if (provided / "classification_task").is_dir():
        return provided
    if (provided / "brisc2025" / "classification_task").is_dir():
        return provided / "brisc2025"
    raise FileNotFoundError("Expected classification_task/ (or brisc2025/classification_task/) under --root")


def load_patient_map(path: Path | None, df: pd.DataFrame, uf: UnionFind) -> dict:
    if path is None:
        return {"patient_id_rows": 0, "patient_ids": 0, "unmatched_rows": 0}
    meta = pd.read_csv(path, dtype=str).fillna("")
    if "source_patient_id" not in meta.columns:
        raise ValueError("Patient map must have source_patient_id column, namespaced like figshare:123")
    if "relative_path" not in meta.columns and "filename" not in meta.columns:
        raise ValueError("Patient map must have relative_path or filename column")
    lookup_path = {row.relative_path: idx for idx, row in df.iterrows()}
    lookup_name = defaultdict(list)
    for idx, row in df.iterrows():
        lookup_name[row.filename].append(idx)
    patients = defaultdict(list)
    unmatched = 0
    for _, row in meta.iterrows():
        patient_id = row.get("source_patient_id", "").strip()
        if not patient_id:
            continue
        idx = None
        rp = row.get("relative_path", "").replace("\\", "/").lstrip("/")
        if rp:
            idx = lookup_path.get(rp)
        if idx is None:
            ids = lookup_name.get(row.get("filename", ""), [])
            if len(ids) == 1:
                idx = ids[0]
        if idx is None:
            unmatched += 1
        else:
            patients[patient_id].append(idx)
    for indices in patients.values():
        for idx in indices[1:]:
            uf.union(indices[0], idx)
    return {"patient_id_rows": sum(map(len, patients.values())),
            "patient_ids": len(patients), "unmatched_rows": unmatched}


def verify_release_manifest(root: Path, df: pd.DataFrame, out: Path) -> dict:
    """Verify sha256 against the publisher manifest when relative_path and sha256 exist."""
    path = root / "manifest.csv"
    if not path.exists():
        return {"present": False, "verified_files": 0, "mismatches": 0, "missing_files": 0,
                "note": "No manifest.csv found; verify dataset version and release manually"}
    manifest = pd.read_csv(path, dtype=str).fillna("")
    if not {"relative_path", "sha256"}.issubset(manifest.columns):
        return {"present": True, "verified_files": 0, "mismatches": 0, "missing_files": 0,
                "note": f"Manifest columns differ from expected: {list(manifest.columns)}"}
    cached = dict(zip(df.relative_path, df.file_sha256))
    errors = []
    checked = 0
    matches = 0
    for _, record in manifest.iterrows():
        rel = str(record["relative_path"]).replace("\\", "/").lstrip("/")
        if rel.startswith("brisc2025/"):
            rel = rel[len("brisc2025/"):]
        expected_hash = str(record["sha256"]).lower().strip()
        if not expected_hash or len(expected_hash) != 64:
            continue
        full = root / rel
        if not full.is_file():
            errors.append({"relative_path": rel, "issue": "missing_file", "expected_sha256": expected_hash})
            continue
        actual_hash = cached.get(rel)
        if actual_hash is None:
            try:
                actual_hash = sha256_file(full)
            except Exception as e:
                errors.append({"relative_path": rel, "issue": f"unreadable: {e}", "expected_sha256": expected_hash})
                continue
        checked += 1
        if actual_hash == expected_hash:
            matches += 1
        else:
            errors.append({"relative_path": rel, "issue": "sha256_mismatch",
                           "expected_sha256": expected_hash, "actual_sha256": actual_hash})
    pd.DataFrame(errors).to_csv(out / "manifest_checksum_issues.csv", index=False)
    return {"present": True, "verified_files": checked, "matching_files": matches,
            "mismatches": sum(x["issue"] == "sha256_mismatch" for x in errors),
            "missing_files": sum(x["issue"] == "missing_file" for x in errors),
            "note": "Manifest compared for entries carrying a valid 64-digit sha256"}


def run(args):
    root = discover_root(Path(args.root).resolve())
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    thumbs = []
    invalid = []
    mask_issues = []
    for split in ("train", "test"):
        for label in LABELS:
            folder = root / "classification_task" / split / label
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing expected classification folder: {folder}")
            imagepaths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            for path in imagepaths:
                rel = path.relative_to(root).as_posix()
                try:
                    thumb, pixel_hash, dims = load_thumb(path)
                    file_hash = sha256_file(path)
                except Exception as exc:
                    invalid.append({"relative_path": rel, "reason": f"unreadable_image: {exc}"})
                    continue
                match = FILENAME_PATTERN.match(path.stem)
                if not match:
                    invalid.append({"relative_path": rel, "reason": "unexpected_filename_pattern"})
                elif match.group(1).lower() != split or CODE_LABEL[match.group(3).lower()] != label:
                    invalid.append({"relative_path": rel, "reason": "filename_label_or_split_conflict"})

                plane = match.group(4).lower() if match else "unknown"
                mask_path = root / "segmentation_task" / split / "masks" / (path.stem + ".png")
                valid_mask = False
                fg_fraction = None
                if label != "no_tumor":
                    if not mask_path.exists():
                        mask_issues.append({"relative_path": rel, "issue": "missing_tumor_mask"})
                    else:
                        try:
                            with Image.open(mask_path) as im:
                                mask = np.asarray(im.convert("L"), dtype=np.uint8)
                            if mask.shape != (dims[1], dims[0]):
                                mask_issues.append({"relative_path": rel, "issue": "mask_shape_mismatch"})
                            else:
                                frac = float(np.mean(mask > 0))  # Supports binary masks encoded as either {0,1} or {0,255}.
                                fg_fraction = frac
                                if frac == 0.0 or frac > 0.75:
                                    mask_issues.append({"relative_path": rel, "issue": f"implausible_tumor_mask_area_{frac:.4f}"})
                                else:
                                    valid_mask = True
                        except Exception as exc:
                            mask_issues.append({"relative_path": rel, "issue": f"unreadable_mask: {exc}"})
                else:
                    if mask_path.exists():
                        mask_issues.append({"relative_path": rel, "issue": "unexpected_mask_for_no_tumor"})
                rows.append({"relative_path": rel,
                             "filename": path.name, "original_split": split,
                             "label": label, "plane": plane,
                             "width": dims[0], "height": dims[1],
                             "file_sha256": file_hash, "pixel_sha256": pixel_hash,
                             "mask_path": mask_path.relative_to(root).as_posix() if mask_path.exists() else "",
                             "valid_mask": valid_mask, "mask_foreground_fraction": fg_fraction})
                thumbs.append(thumb)
    if not rows:
        raise ValueError("No usable images found")
    df = pd.DataFrame(rows)
    df.index = pd.RangeIndex(len(df))
    df.to_csv(out / "inventory.csv", index=False)
    manifest_info = verify_release_manifest(root, df, out)
    pd.DataFrame(invalid, columns=["relative_path", "reason"]).to_csv(out / "invalid_files.csv", index=False)
    pd.DataFrame(mask_issues, columns=["relative_path", "issue"]).to_csv(out / "mask_issues.csv", index=False)

    uf = UnionFind(len(df))
    pair_rows = []
    exact_index = defaultdict(list)
    for idx, row in df.iterrows():
        exact_index[("file", row.file_sha256)].append(idx)
        exact_index[("pixels", row.pixel_sha256)].append(idx)
    seen_exact = set()
    for (kind, _), indices in exact_index.items():
        for idx in indices[1:]:
            x, y = sorted((indices[0], idx))
            if (x, y) not in seen_exact:
                seen_exact.add((x, y))
                pair_rows.append({"id1": x, "id2": y, "type": "exact_file_or_pixels",
                                  "phash_distance": 0, "ncc": 1.0, "ssim": 1.0,
                                  "orientation": 0, "action": "group"})
            uf.union(x, y)

    base_hashes = [phash_int(t) for t in thumbs]
    tree = BKTree()
    for i, h in enumerate(base_hashes):
        tree.add(h, i)

    candidate_distances = {}
    print(f"Perceptual scan of {len(df)} images (8 orientations, Hamming radius {args.phash_radius})...", flush=True)
    for idx, thumb in enumerate(thumbs):
        for trans in orientations(thumb):
            for other, distance in tree.search(phash_int(trans), args.phash_radius):
                if other <= idx:
                    continue
                key = (idx, other)
                if key in seen_exact:
                    continue
                candidate_distances[key] = min(distance, candidate_distances.get(key, 65))
        if len(candidate_distances) > args.max_candidates:
            raise RuntimeError("Candidate count exceeded maximum; review thresholds before proceeding")

    print(f"Verifying {len(candidate_distances)} perceptual candidates...", flush=True)
    for (i, j), distance in sorted(candidate_distances.items()):
        corr, similarity, orientation = verify_pair(thumbs[i], thumbs[j])
        if corr >= args.ncc_threshold and similarity >= args.ssim_threshold:
            action = "group"
            uf.union(i, j)
        elif corr >= args.review_ncc:
            action = "review"
        else:
            continue
        pair_rows.append({"id1": i, "id2": j, "type": "perceptual_candidate",
                          "phash_distance": distance, "ncc": round(corr, 5),
                          "ssim": round(similarity, 5), "orientation": orientation,
                          "action": action})

    patient_info = load_patient_map(Path(args.patient_map) if args.patient_map else None, df, uf)
    pair_df = pd.DataFrame(pair_rows, columns=["id1", "id2", "type", "phash_distance", "ncc", "ssim", "orientation", "action"])
    if len(pair_df):
        for side in (1, 2):
            pair_df[f"path{side}"] = pair_df[f"id{side}"].map(df.relative_path)
            pair_df[f"label{side}"] = pair_df[f"id{side}"].map(df.label)
            pair_df[f"original_split{side}"] = pair_df[f"id{side}"].map(df.original_split)
        pair_df["cross_original_split"] = pair_df.original_split1 != pair_df.original_split2
        pair_df["conflicting_labels"] = pair_df.label1 != pair_df.label2
    pair_df.to_csv(out / "duplicate_candidates.csv", index=False)

    roots = [uf.find(i) for i in range(len(df))]
    root_to_idxs = defaultdict(list)
    for i, rootid in enumerate(roots):
        root_to_idxs[rootid].append(i)
    group_name = {rootid: hashlib.sha256(min(df.iloc[i].relative_path for i in ids).encode()).hexdigest()[:16]
                  for rootid, ids in root_to_idxs.items()}
    df["audit_group_id"] = [group_name[r] for r in roots]
    label_conflicts = []
    original_overlap = []
    for rid, ids in root_to_idxs.items():
        labelset = set(df.iloc[ids].label)
        splitset = set(df.iloc[ids].original_split)
        if len(labelset) > 1:
            label_conflicts.append({"audit_group_id": group_name[rid], "labels": sorted(labelset),
                                    "paths": [df.iloc[i].relative_path for i in ids]})
        if len(splitset) > 1:
            original_overlap.append(group_name[rid])
    conflicts = set(d["audit_group_id"] for d in label_conflicts)
    df["quarantined_conflicting_labels"] = df.audit_group_id.isin(conflicts)
    df.to_csv(out / "inventory_with_groups.csv", index=False)
    with (out / "label_conflict_groups.json").open("w") as f:
        json.dump(label_conflicts, f, indent=2)

    eligible = df[~df.quarantined_conflicting_labels].copy()
    if eligible.empty:
        raise RuntimeError("All groups quarantined; cannot propose split")
    n_groups = eligible.audit_group_id.nunique()
    if n_groups < 6:
        raise RuntimeError("Fewer than six groups after audit; cannot produce six-fold proposal")
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=args.seed)
    split_by_index = {}
    for fold, (_tr, holdout) in enumerate(sgkf.split(eligible.relative_path, eligible.label, groups=eligible.audit_group_id)):
        purpose = "test" if fold == 0 else "validation" if fold == 1 else "train"
        for iloc in holdout:
            ix = eligible.index[iloc]
            split_by_index[ix] = purpose
    eligible["proposed_split"] = eligible.index.map(split_by_index)
    eligible["is_final"] = False
    eligible.to_csv(out / "PROVISIONAL_splits.csv", index=False)
    breakdown = eligible.groupby(["proposed_split", "label"]).size().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0)
    breakdown.to_csv(out / "provisional_split_counts.csv")
    missing_class = any((breakdown.reindex(index=["train", "validation", "test"], fill_value=0) == 0).any(axis=1))
    if missing_class:
        print("WARNING: At least one proposed split lacks a class. Review group assignment.")

    report = {
        "audit_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": "BRISC 2025",
        "root": str(root),
        "version": "VERIFY_KAGGLE_VERSION_AND_RELEASE_MANUALLY",
        "n_classification_images": len(df),
        "class_counts": df.label.value_counts().to_dict(),
        "original_split_counts": df.original_split.value_counts().to_dict(),
        "expected_published_class_counts": EXPECTED,
        "published_counts_match": df.label.value_counts().reindex(LABELS, fill_value=0).to_dict() == EXPECTED,
        "valid_tumor_masks": int(df.valid_mask.sum()),
        "invalid_file_flags": len(invalid),
        "mask_issue_flags": len(mask_issues),
        "duplicate_candidate_pairs_reported": len(pair_df),
        "duplicate_pairs_algorithmically_grouped": int(sum(p["action"] == "group" for p in pair_rows)),
        "perceptual_candidates_for_manual_review": int(sum(p["action"] == "review" for p in pair_rows)),
        "original_train_test_groups_overlapping": len(original_overlap),
        "conflicting_label_groups_quarantined": len(label_conflicts),
        "n_groups_after_audit": n_groups,
        "patient_mapping": patient_info,
        "release_manifest_check": manifest_info,
        "split_counts": breakdown.to_dict(orient="index"),
        "split_missing_any_class": bool(missing_class),
        "thresholds": {"phash_hamming_radius": args.phash_radius,
                       "auto_group_ncc": args.ncc_threshold,
                       "auto_group_ssim": args.ssim_threshold,
                       "review_ncc": args.review_ncc},
        "status": "PROVISIONAL_NOT_PATIENT_LEVEL_VALIDATED",
        "warnings": [
            "Similarity screening may miss cropping, contrast-modified, or same-patient different-slice leakage.",
            "Visual inspection is required for candidate pairs, label conflicts, and suspicious artifacts.",
            "Patient-source tracing is required before claiming patient-level independence.",
            "Do not use this provisional split as an audited clinical test set without completing review.",
        ],
    }
    with (out / "audit_report.json").open("w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k in [
        "n_classification_images", "valid_tumor_masks", "duplicate_candidate_pairs_reported",
        "original_train_test_groups_overlapping", "conflicting_label_groups_quarantined", "status"]}, indent=2))
    print(f"Reports saved to {out}")


def main():
    ap = argparse.ArgumentParser(description="BRISC image/mask audit and provisional grouped splits")
    ap.add_argument("--root", required=True, help="Folder containing brisc2025 or classification_task")
    ap.add_argument("--out", default="./brisc_audit_output")
    ap.add_argument("--patient-map", default=None, help="Optional CSV with relative_path/filename and source_patient_id")
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--phash-radius", type=int, default=8)
    ap.add_argument("--ncc-threshold", type=float, default=0.97)
    ap.add_argument("--ssim-threshold", type=float, default=0.94)
    ap.add_argument("--review-ncc", type=float, default=0.90)
    ap.add_argument("--max-candidates", type=int, default=250000)
    args = ap.parse_args()
    try:
        run(args)
    except Exception as e:
        print(f"AUDIT FAILED: {e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
