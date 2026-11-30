"""Read-only suitability screen, with no model fitting or test scoring."""

import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "output/mri_final_working"
RAW = ROOT / "data/raw/bdneuro_mri_v9"
CLASSES = ("glioma", "meningioma", "pituitary", "no_tumor")


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fingerprints(row):
    path = RAW / row["relative_path"]
    assert digest(path) == row["file_sha256"]
    with Image.open(path) as image:
        gray = image.convert("L")
        assert hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest() == row["pixel_sha256"]
        thumb = np.array(ImageOps.pad(gray, (64, 64), method=Image.Resampling.BILINEAR), dtype=np.float32)
    hashes = []
    vectors = []
    for i in range(4):
        rotated = np.rot90(thumb, i)
        for transformed in (rotated, np.fliplr(rotated)):
            spectrum = dctn(transformed, norm="ortho")[:8, :8]
            hashes.append(np.frombuffer(np.packbits(spectrum > np.median(spectrum)), dtype=">u8")[0])
            flat = transformed.ravel().copy()
            flat -= flat.mean()
            norm = np.linalg.norm(flat)
            vectors.append(flat / norm if norm else flat)
    return np.array(hashes, dtype=np.uint64), np.array(vectors)


def compare(first, second):
    left_rows, left_features = first
    right_rows, right_features = second
    right_hashes = np.array([hashes[0] for hashes, _ in right_features])
    right_vectors = np.array([vecs[0] for _, vecs in right_features])
    exact_file = set()
    exact_pixels = set()
    near = {}
    second_files = {}
    second_pixels = {}
    for j, row in enumerate(right_rows):
        second_files.setdefault(row["file_sha256"], []).append(j)
        second_pixels.setdefault(row["pixel_sha256"], []).append(j)
    for i, ((hashes, vectors), row) in enumerate(zip(left_features, left_rows, strict=True)):
        exact_file.update((i, j) for j in second_files.get(row["file_sha256"], ()))
        exact_pixels.update((i, j) for j in second_pixels.get(row["pixel_sha256"], ()))
        for code, vector in zip(hashes, vectors, strict=True):
            indices = np.flatnonzero(np.bitwise_count(right_hashes ^ code) <= 6)
            if indices.size:
                scores = right_vectors[indices] @ vector
                for j, score in zip(indices[scores >= .97], scores[scores >= .97], strict=True):
                    pair = (i, int(j))
                    near[pair] = max(float(score), near.get(pair, 0))
    for pair in exact_file | exact_pixels:
        near.pop(pair, None)
    examples = []
    for (i, j), score in sorted(near.items(), key=lambda item: -item[1])[:5]:
        examples.append({"left": left_rows[i]["relative_path"], "right": right_rows[j]["relative_path"],
                         "thumbnail_correlation": score})
    return {"exact_file_pairs": len(exact_file), "exact_decoded_pixel_pairs": len(exact_pixels),
            "perceptual_candidate_pairs": len(near), "left_images_flagged": len({i for i, _ in near}),
            "right_images_flagged": len({j for _, j in near}),
            "candidate_pairs_with_disagreeing_folder_labels": sum(left_rows[i]["class_label"] != right_rows[j]["class_label"]
                                                                   for i, j in near),
            "strongest_examples_for_adjudication": examples}


def metrics(path):
    data = rows(path)
    matrix = np.zeros((4, 4), dtype=int)
    for row in data:
        matrix[int(row["y_true"]), int(row["y_pred"])] += 1
    scores = {}
    for idx, label in enumerate(CLASSES):
        tp = int(matrix[idx, idx])
        predicted = int(matrix[:, idx].sum())
        support = int(matrix[idx, :].sum())
        scores[label] = {"support": support, "precision": tp / predicted, "recall": tp / support,
                         "f1": 2 * tp / (predicted + support)}
    return {"n": len(data), "accuracy": float(matrix.trace() / len(data)), "confusion_matrix": matrix.tolist(),
            "macro_f1": float(np.mean([score["f1"] for score in scores.values()])), "classes": scores}


def main():
    source = WORK / "data/extensions/external_audit/audit.csv"
    manifest = json.loads((WORK / "reproducibility/mri_research_freeze.json").read_text(encoding="utf-8"))
    assert digest(source) == manifest["file_sha256"][source.relative_to(WORK).as_posix()]
    data = rows(source)
    groups = {}
    for split in ("train", "val", "test"):
        selected = [row for row in data if row["publisher_split"] == split and row["eligible"] == "True"]
        groups[split] = selected, [fingerprints(row) for row in selected]
    verdict = {"reference": "Existing BRISC-overlap screen. BDNeuro v9 IDs unavailable.",
               "split_class_counts": {split: dict(Counter(row["class_label"] for row in group))
                                      for split, (group, _) in groups.items()},
               "screen": "Exact bytes and decoded pixels. Additional 64x64 letterboxed grayscale perceptual candidates use pHash distance <=6 and normalized correlation >=0.97 after rotations/reflections. Candidates are not verified duplicates or identities.",
               "cross_partition": {f"{a}_vs_{b}": compare(groups[a], groups[b]) for a, b in combinations(groups, 2)}}
    baseline = {}
    validation_membership = None
    for arm in ("M7", "M8"):
        name = f"resnet50_{arm}_seed53"
        paths = {
            "validation": f"experiments/runs/{name}/best_validation_predictions.csv",
            "historical_BRISC_test": f"data/e03/evaluations/{name}/clean/predictions.csv",
            "screened_BDNeuro": f"data/extensions/external/{name}/predictions.csv",
        }
        for relative in paths.values():
            assert digest(WORK / relative) == manifest["file_sha256"][relative], relative
        member_ids = [row["sample_id"] for row in rows(WORK / paths["validation"])]
        if validation_membership is not None:
            assert member_ids == validation_membership
        validation_membership = member_ids
        baseline[arm] = {split: metrics(WORK / path) for split, path in paths.items()}
    verdict["historical_matched_seed53"] = baseline
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
