"""Audit the input gate on synthetic controls and the frozen development splits."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

from launch_mri_input_staging_v1 import PROJECT, RELEASE, load_staging


SEED = 20261129


def audit(out):
    server, model, runtime, _, policy, _ = load_staging()
    from research_staging.mri_input_v1 import fixtures, input_quality

    frozen = server.frozen
    manifest = RELEASE / "data/splits/brisc_grouped_v3_e02_masks.csv"
    data_root = PROJECT / "data/raw/brisc2025/brisc2025"
    development = defaultdict(list)
    rejected = []
    controls = {"clearly_invalid": [], "review_required": [], "ambiguous": []}
    start = perf_counter()
    for category, cases in (("clearly_invalid", fixtures.invalid_cases()),
                            ("review_required", fixtures.review_cases()),
                            ("ambiguous", fixtures.ambiguous_cases())):
        for name, content, *expected in cases:
            row = {"name": name, "sha256": sha256(content).hexdigest(), "expected": expected[0] if expected else "basic_screen_pass"}
            try:
                input_quality.validate_slice(content)
                row.update(state="BASIC_SCREEN_PASSED")
            except input_quality.InputRejected as exc:
                row.update(exc.payload())
            assert row.get("error_code", "basic_screen_pass") == row["expected"], row
            controls[category].append(row)

    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            split = row["final_split"]
            if split not in {"train", "validation"}:
                continue
            path = data_root / row["relative_path"]
            content = path.read_bytes()
            assert sha256(content).hexdigest() == row["file_sha256"], path
            with frozen.open_upload(content) as source, source.convert("L") as gray:
                size = gray.size
                hist = gray.histogram()
                n = size[0] * size[1]
                lo, hi = gray.getextrema()
            present = sum(hist[11:])
            positive_quantiles = []
            for fraction in (0.05, 0.95):
                mass = 0
                for level in range(11, 256):
                    mass += hist[level]
                    if mass >= fraction * present:
                        positive_quantiles.append(level)
                        break
            entry = {"path": row["relative_path"], "sha256": row["file_sha256"], "split": split,
                     "class": row["class_label"], "size": size, "native_span": hi - lo,
                     "three_level_mass": max(sum(hist[i:i + 3]) for i in range(254)) / n,
                     "zero_mass": hist[0] / n, "end_level_mass": (hist[0] + hist[-1]) / n,
                     "byte_count": len(content), "foreground_90_span": positive_quantiles[1] - positive_quantiles[0]}
            try:
                input_quality.validate_slice(content)
                entry.update(state="BASIC_SCREEN_PASSED")
            except input_quality.InputRejected as exc:
                entry.update(exc.payload())
                rejected.append(entry)
            development[split, row["class_label"]].append(entry)

    rows = [r for group in development.values() for r in group]
    rng = random.Random(SEED)
    subset = [r for key in sorted(development) for r in rng.sample(development[key], 4)]
    examples = {
        "largest_black_background": max(rows, key=lambda r: r["zero_mass"]),
        "lowest_foreground_contrast": min(rows, key=lambda r: r["foreground_90_span"]),
        "most_rectangular": max(rows, key=lambda r: max(r["size"]) / min(r["size"])),
        "smallest_short_edge": min(rows, key=lambda r: min(r["size"])),
        "largest_long_edge": max(rows, key=lambda r: max(r["size"])),
    }
    selected = {r["path"]: r for r in subset + list(examples.values())}
    parity = []
    for entry in selected.values():
        if entry["state"] != "BASIC_SCREEN_PASSED":
            continue
        content = (data_root / entry["path"]).read_bytes()
        with frozen.open_upload(content) as source:
            expected, _, _ = frozen.prepare_slice(source)
        assert frozen.torch.equal(expected, input_quality.validate_slice(content))
        before = frozen.predict(model, content, policy=policy)
        after = server.predict_slice(model, content, policy=policy)
        delta = max(abs(before["scores"][label] - after["scores"][label]) for label in before["scores"])
        assert delta <= 1e-6 and before["abstained"] == after["abstained"] and before["score_threshold"] == after["score_threshold"]
        assert max(before["scores"], key=before["scores"].get) == max(after["scores"], key=after["scores"].get)
        parity.append({**entry, "exact_tensor": True, "max_score_delta": delta,
                       "abstained": after["abstained"], "top": max(after["scores"], key=after["scores"].get)})

    out.mkdir(parents=True, exist_ok=False)
    evidence = {"runtime": runtime, "seed": SEED, "development_groups": [
        {"split": key[0], "class": key[1], "n": len(group), "states": dict(Counter(r["state"] for r in group))}
        for key, group in sorted(development.items())], "development_n": len(rows), "development_rejected": rejected,
        "native_span_min": min(r["native_span"] for r in rows),
        "max_three_level_mass": max(r["three_level_mass"] for r in rows),
        "controls": controls, "development_examples": examples, "score_parity": parity,
        "temperature": policy["temperature"], "threshold": policy["threshold"], "elapsed_seconds": round(perf_counter() - start, 2)}
    (out / "input_audit.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    (out / "development_gate_rows.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (out / "blank.png").write_bytes(next(fixtures.invalid_cases())[1])
    montage, _ = fixtures.mixed_montage()
    (out / "mixed_montage.png").write_bytes(montage)

    first = next(r for r in parity if r["split"] == "validation")
    sample = frozen.predict(model, (data_root / first["path"]).read_bytes(), policy=policy)
    medicine_comparator = {"case": {"audit_record": {"file_sha256": first["sha256"]}, "path": first["path"],
                                   "runtime": runtime, "threshold": policy["threshold"],
                                   "live_scaled_scores": sample["scores"], "abstained": sample["abstained"]}}
    (out / "development_browser_reference.json").write_text(json.dumps(medicine_comparator, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} development files, {len(rejected)} stops, {len(parity)} score parity checks, {evidence['elapsed_seconds']}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    audit(parser.parse_args().out_dir)
