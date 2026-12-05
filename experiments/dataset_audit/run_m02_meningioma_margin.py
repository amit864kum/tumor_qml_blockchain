"""Test one meningioma-specific margin term against the M01 classical head."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch
from torch.nn import functional as F

from . import run_m01_matched_heads as m01


common = m01.common
M01_OUTPUT = m01.ROOT / "output/m01_matched_heads_20261203"
MENINGIOMA = common.CLASS_ORDER.index("meningioma")
MARGIN = 1.0
COEFFICIENT = 0.10
TIME_BUDGET = 120
ARMS = ("control", "margin")


def margin_penalty(logits, eligible):
    """Average the positive margin shortfall over eligible meningioma rows."""
    focused = logits[eligible]
    rivals = torch.cat((focused[:, :MENINGIOMA], focused[:, MENINGIOMA + 1:]), dim=1)
    shortfall = F.relu(MARGIN + rivals.amax(dim=1) - focused[:, MENINGIOMA])
    return shortfall.sum() / eligible.sum().clamp_min(1)


def fit_margin(head, train, check_budget):
    optimizer = torch.optim.Adam(head.parameters(), lr=common.LR)
    eligible = train["target"] == MENINGIOMA
    head.train()
    start = perf_counter()
    for _ in range(common.STEPS):
        check_budget()
        optimizer.zero_grad(set_to_none=True)
        logits = head(train["features"])
        ce = F.cross_entropy(logits, train["target"])
        penalty = margin_penalty(logits, eligible)
        loss = ce + COEFFICIENT * penalty
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite M02 training loss")
        loss.backward()
        optimizer.step()
    return {"fit_wall_seconds": perf_counter() - start, "last_step_loss": loss.item(),
            "last_step_cross_entropy": ce.item(), "last_step_margin_penalty": penalty.item()}


def summarize(values):
    scalars = {key: {"mean": mean(row[key] for row in values), "sd": stdev(row[key] for row in values)}
               for key in ("accuracy", "macro_f1")}
    for label, key in (("meningioma", "recall"), ("meningioma", "precision"),
                       ("pituitary", "precision"), ("pituitary", "recall")):
        scalars[f"{label}_{key}"] = mean(row["class_metrics"][label][key] for row in values)
    scalars["meningioma_correct_count_across_seeds"] = sum(row["confusion"][1][1] for row in values)
    scalars["no_tumor_ranked_tumor_count_across_seeds"] = sum(row["no_tumor_ranked_tumor"] for row in values)
    scalars["no_tumor_ranked_pituitary_count_across_seeds"] = sum(row["confusion"][3][2] for row in values)
    return scalars


def progression(summaries, paired):
    control, margin = (summaries[arm] for arm in ARMS)
    gain = margin["macro_f1"]["mean"] - control["macro_f1"]["mean"]
    checks = {
        "mean_macro_f1_gain_at_least_0_02": round(gain, 12) >= 0.02,
        "macro_f1_gains_in_at_least_two_seeds": sum(row["macro_f1_delta"] > 0 for row in paired.values()) >= 2,
        "at_least_two_additional_meningiomas_correct_per_seed_on_average": (
            margin["meningioma_correct_count_across_seeds"] - control["meningioma_correct_count_across_seeds"]
            >= 2 * len(m01.SEEDS)),
        "pituitary_mean_precision_held": margin["pituitary_precision"] >= control["pituitary_precision"],
        "pituitary_mean_recall_held": margin["pituitary_recall"] >= control["pituitary_recall"],
        "no_tumor_to_tumor_held": margin["no_tumor_ranked_tumor_count_across_seeds"]
        <= control["no_tumor_ranked_tumor_count_across_seeds"],
        "no_tumor_to_pituitary_held": margin["no_tumor_ranked_pituitary_count_across_seeds"]
        <= control["no_tumor_ranked_pituitary_count_across_seeds"],
    }
    return {"macro_f1_delta": gain, "advance_margin": all(checks.values()), "checks": checks}


@torch.no_grad()
def compare_control(seed, split, batch, logits):
    from tfbi_hqml.research_io import read_csv

    rows = read_csv(M01_OUTPUT / f"C4_seed{seed}_{split}.csv")
    if [r["sample_id"] for r in rows] != batch["sample_ids"]:
        raise ValueError(f"M01 control row order changed for {seed} {split}")
    if [common.CLASS_ORDER.index(r["reference"]) for r in rows] != batch["target"].tolist():
        raise ValueError(f"M01 control labels changed for {seed} {split}")
    expected = torch.tensor([[float(r[f"logit_{label}"]) for label in common.CLASS_ORDER] for r in rows])
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)
    if logits.argmax(1).tolist() != [common.CLASS_ORDER.index(r["top_rank"]) for r in rows]:
        raise ValueError(f"M01 control rankings changed for {seed} {split}")
    return (logits - expected).abs().max().item()


def run(output):
    from tfbi_hqml.research_io import write_csv, write_json

    start = perf_counter()

    def check_budget():
        if perf_counter() - start > TIME_BUDGET:
            raise TimeoutError("M02 head fitting exceeded its two-minute budget")

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data, pinned = m01.load_development()
    m01_protocol = json.loads((M01_OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    if (m01_protocol["pinned_file_sha256"] != pinned or m01_protocol["seeds"] != list(m01.SEEDS)
            or m01_protocol["steps"] != common.STEPS or m01_protocol["lr"] != common.LR):
        raise ValueError("M02 inputs or fit settings differ from the M01 control")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "scope": "Exploratory development-only BRISC head comparison",
        "reference": "M01 classical C4 on shared frozen whole-slice features at 224 x 224",
        "primary": "Mean validation macro F1 across matched seeds 17, 29 and 53",
        "control": "Unweighted cross-entropy", "intervention": "CE plus a meningioma-only strongest-rival hinge term",
        "coefficient": COEFFICIENT, "target_logit_gap": MARGIN,
        "denominators": "CE over all training slices, hinge over all training meningiomas",
        "seeds": m01.SEEDS, "steps": common.STEPS, "lr": common.LR, "optimizer": "full-batch Adam",
        "progression": {
            "minimum_mean_macro_f1_delta": 0.02, "minimum_seeds_with_gain": 2,
            "minimum_average_additional_correct_meningiomas_per_seed": 2,
            "safeguards": "Pituitary mean precision and recall must hold. No increase in no-tumor calls of any tumor or pituitary.",
        },
        "selection": "Final step only after all fits, no calibration or acceptance threshold",
        "validation_support": common.EXPECTED_SUPPORT["validation"],
        "pinned_file_sha256": pinned, "m01_protocol_sha256": common.sha256(M01_OUTPUT / "protocol.json"),
        "runner_sha256": common.sha256(Path(__file__)), "torch": str(torch.__version__),
        "elapsed_budget_seconds": TIME_BUDGET,
    })

    fits = {}
    for seed in m01.SEEDS:
        for arm, fit in zip(ARMS, (common.fit, fit_margin), strict=True):
            head = common.make_head("C4", seed)
            timings = fit(head, data["train"], check_budget)
            fits[seed, arm] = head.eval(), timings
            print(f"Finished {arm}, seed {seed}", flush=True)

    results, predictions, parity = {}, {}, {}
    with torch.no_grad():
        for (seed, arm), (head, timings) in fits.items():
            name = f"{arm}_seed{seed}"
            results[name] = {"seed": seed, "arm": arm, **timings}
            for split, batch in data.items():
                logits = head(batch["features"])
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Nonfinite {split} outputs for {name}")
                if arm == "control":
                    parity[f"{seed}_{split}"] = compare_control(seed, split, batch, logits)
                ranks = logits.argmax(1)
                results[name][split] = common.all_metrics(batch["target"], ranks)
                common.write_predictions(output / f"{name}_{split}.csv", batch, logits, write_csv)
                if split == "validation":
                    predictions[seed, arm] = ranks
            checkpoint = output / f"{name}.pt"
            torch.save(head.state_dict(), checkpoint)
            results[name]["checkpoint_sha256"] = common.sha256(checkpoint)

    paired = {}
    target = data["validation"]["target"]
    for seed in m01.SEEDS:
        before, after = (predictions[seed, arm] == target for arm in ARMS)
        control, margin = (results[f"{arm}_seed{seed}"]["validation"] for arm in ARMS)
        paired[seed] = {"macro_f1_delta": margin["macro_f1"] - control["macro_f1"],
                        "corrected_errors": int((after & ~before).sum()),
                        "new_errors": int((before & ~after).sum())}
    summaries = {arm: summarize([results[f"{arm}_seed{seed}"]["validation"] for seed in m01.SEEDS])
                 for arm in ARMS}
    write_json(output / "results.json", {
        "completed_fits": len(fits), "results": results, "validation_summary": summaries,
        "control_max_abs_logit_diff_vs_m01": parity, "paired": paired,
        "progression": progression(summaries, paired), "wall_seconds": perf_counter() - start,
    })
    print(f"Completed M02 comparison in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
