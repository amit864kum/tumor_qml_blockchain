"""Compare matched C4 and Q4 heads on the existing 224-pixel MRI descriptors."""

import argparse
import json
import platform
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter, process_time

import torch

from . import phase7_fixed_features as common


ROOT = common.ROOT
WORK = common.WORK
ARCHIVE = ROOT / "output/spatial_pooling_exploratory_20261201"
MEMBERSHIP_SHA = "1e9615b6c21b725b7fd40185170d877aee3481f3e7009e49e1385d581dadeff5"
PCA_SHA = "823cfca54a241f8628994e6dcb2bd8668c6490fa16957596c0edb33d19833c92"
INPUT_WIDTH = 4097
SEEDS = (17, 29, 53)
HEADS = ("C4", "Q4")
WALL_BUDGET = 300
CPU_BUDGET = 900


def load_development():
    from tfbi_hqml.research_io import read_csv

    protocol = json.loads((ARCHIVE / "protocol.json").read_text(encoding="utf-8"))
    receipt = json.loads((ARCHIVE / "cache_receipt.json").read_text(encoding="utf-8"))
    pinned = {
        ARCHIVE / "membership.csv": MEMBERSHIP_SHA,
        ARCHIVE / "cached_descriptors.pt": receipt["feature_sha256"],
        ARCHIVE / "train_only_pca.pt": PCA_SHA,
        ARCHIVE / "run.py": protocol["runner_sha256"],
        WORK / "experiments/runs/resnet50_M8_seed53/best.pt": protocol["checkpoint_sha256"],
        WORK / "src/tfbi_hqml/mri_app_policy.json": protocol["policy_sha256"],
    }
    verified = common.verify_source()
    if verified != protocol["verified_sources"]:
        raise ValueError("Frozen source or dataset hashes differ from the cache protocol")
    for path, expected in pinned.items():
        if common.sha256(path) != expected:
            raise ValueError(f"Pinned M01 input changed: {path}")

    rows = read_csv(ARCHIVE / "membership.csv")
    cache = torch.load(ARCHIVE / "cached_descriptors.pt", map_location="cpu", weights_only=True, mmap=True)
    transform = torch.load(ARCHIVE / "train_only_pca.pt", map_location="cpu", weights_only=True)["global"]
    if set(cache) != {"train", "validation"} or transform["basis"].shape != (INPUT_WIDTH, common.DIMENSIONS):
        raise ValueError("Unexpected training-only transform or feature partitions")
    data = {}
    for split, batch in cache.items():
        members = [row for row in rows if row["split"] == split]
        labels = [common.CLASS_ORDER.index(row["label"]) for row in members]
        if batch["sample_ids"] != [row["sample_id"] for row in members] or batch["target"].tolist() != labels:
            raise ValueError(f"Unexpected {split} membership or labels")
        if tuple(labels.count(i) for i in range(len(common.CLASS_ORDER))) != common.EXPECTED_SUPPORT[split]:
            raise ValueError(f"Unexpected {split} class support")
        centered = (batch["embeddings"][:, :INPUT_WIDTH] - transform["center"]).contiguous()
        features = (centered @ transform["basis"]) / transform["scale"]
        if not torch.isfinite(features).all():
            raise ValueError(f"Nonfinite processed {split} features")
        data[split] = {"features": features, "target": batch["target"].clone(),
                       "sample_ids": batch["sample_ids"]}
    return data, {path.relative_to(ROOT).as_posix(): sha for path, sha in pinned.items()}


@torch.no_grad()
def compare_seed53(head, kind, validation):
    from tfbi_hqml.research_io import read_csv

    rows = read_csv(ARCHIVE / f"global_{kind}_validation.csv")
    if [r["sample_id"] for r in rows] != validation["sample_ids"]:
        raise ValueError("Archived seed-53 prediction order changed")
    if [common.CLASS_ORDER.index(r["reference"]) for r in rows] != validation["target"].tolist():
        raise ValueError("Archived seed-53 reference labels changed")
    expected = torch.tensor([[float(row[f"logit_{label}"]) for label in common.CLASS_ORDER] for row in rows])
    scores = head.eval()(validation["features"])
    torch.testing.assert_close(scores, expected, rtol=1e-5, atol=1e-5)
    if scores.argmax(1).tolist() != [common.CLASS_ORDER.index(r["top_rank"]) for r in rows]:
        raise ValueError("Archived seed-53 prediction ranks changed")
    return float((scores - expected).abs().max())


def run(output):
    import pennylane
    from tfbi_hqml.research_io import write_csv, write_json

    wall, cpu = perf_counter(), process_time()

    def check_budget():
        if perf_counter() - wall >= WALL_BUDGET or process_time() - cpu >= CPU_BUDGET:
            raise TimeoutError("M01 exceeded the head-fitting budget")

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data, pinned = load_development()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "scope": "Exploratory BRISC development-only comparison on the previously used split",
        "primary": "Mean validation macro F1 across the three fixed seeds",
        "class_checks": ["meningioma-to-glioma", "meningioma-to-pituitary", "no-tumor-to-pituitary",
                         "meningioma recall", "pituitary precision and recall", "no-tumor false positives"],
        "shared_features": "Frozen MRI-trained seed-53 ResNet-50 and attention, 224 pixels, archived training-only 16-coordinate PCA",
        "heads": HEADS, "seeds": SEEDS, "steps": common.STEPS, "lr": common.LR, "optimizer": "full-batch Adam",
        "selection": "Score every fixed final step after all fits, without threshold fitting",
        "class_order": common.CLASS_ORDER, "split_supports": common.EXPECTED_SUPPORT, "pinned_file_sha256": pinned,
        "runner_sha256": common.sha256(Path(__file__)), "shared_training_code_sha256": common.sha256(Path(common.__file__)),
        "wall_budget_seconds": WALL_BUDGET, "cpu_budget_seconds": CPU_BUDGET,
        "python": platform.python_version(), "torch": str(torch.__version__), "pennylane": pennylane.__version__,
    })

    replay = {}
    for kind in HEADS:
        head = common.make_head(kind, 53)
        head.load_state_dict(torch.load(ARCHIVE / f"global_{kind}_head.pt", map_location="cpu", weights_only=True))
        replay[kind] = compare_seed53(head, kind, data["validation"])

    fits = {}
    for seed in SEEDS:
        heads = {kind: common.make_head(kind, seed) for kind in HEADS}
        for name in ("project", "classifier"):
            a, b = (getattr(heads[kind], name) for kind in HEADS)
            if not all(torch.equal(v, w) for v, w in zip(a.parameters(), b.parameters(), strict=True)):
                raise ValueError(f"Shared head initialization differs at seed {seed}")
        for kind, head in heads.items():
            if sum(p.numel() for p in head.parameters()) != common.PARAMETERS[kind]:
                raise ValueError(f"Unexpected number of parameters in {kind}")
            timings = common.fit(head, data["train"], check_budget)
            fits[seed, kind] = head.eval(), timings
            print(f"Finished {kind}, seed {seed}", flush=True)

    results, predictions = {}, {}
    refit_replay = {}
    with torch.no_grad():
        for (seed, kind), (head, timings) in fits.items():
            check_budget()
            name = f"{kind}_seed{seed}"
            head.eval()
            results[name] = {"seed": seed, "head": kind, **timings}
            for split, batch in data.items():
                logits = head(batch["features"])
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Nonfinite {split} outputs for {name}")
                ranks = logits.argmax(1)
                results[name][split] = common.all_metrics(batch["target"], ranks)
                common.write_predictions(output / f"{name}_{split}.csv", batch, logits, write_csv)
                if split == "validation":
                    predictions[seed, kind] = ranks
            if seed == 53:
                refit_replay[kind] = compare_seed53(head, kind, data["validation"])
            path = output / f"{name}.pt"
            torch.save(head.state_dict(), path)
            results[name]["checkpoint_sha256"] = common.sha256(path)

    targets = data["validation"]["target"]
    paired = {}
    for seed in SEEDS:
        c, q = (predictions[seed, kind] == targets for kind in HEADS)
        paired[seed] = {
            "q4_minus_c4_macro_f1": results[f"Q4_seed{seed}"]["validation"]["macro_f1"]
            - results[f"C4_seed{seed}"]["validation"]["macro_f1"],
            "q4_corrected_c4_errors": int((q & ~c).sum()), "q4_new_errors": int((c & ~q).sum()),
        }
    aggregate = {}
    for kind in HEADS:
        metrics = [results[f"{kind}_seed{seed}"]["validation"] for seed in SEEDS]
        aggregate[kind] = {key: {"mean": mean(row[key] for row in metrics), "sd": stdev(row[key] for row in metrics)}
                           for key in ("accuracy", "macro_f1")}
    write_json(output / "results.json", {
        "completed_fits": len(fits), "results": results, "validation_summary": aggregate, "paired": paired,
        "archived_seed53_max_abs_logit_diff": replay, "refitted_seed53_max_abs_logit_diff": refit_replay,
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    })
    print(f"Completed the six matched fits in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
