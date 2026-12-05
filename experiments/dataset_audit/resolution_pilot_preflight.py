"""Check the screened resolution pilot inputs or time one synthetic CPU arm."""

import argparse
import ctypes
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from PIL import Image, __version__ as pillow_version
from torch.utils.data import DataLoader

from tfbi_hqml.data import BRISCDataset, CLASS_IDS, _data_path, _read_manifest, prepare_slice
from .audit_resolution_pilot import DATA_ROOT, DEVELOPMENT, MANIFEST, PRIOR, ROOT, digest, read_csv


MANIFEST_SHA256 = "cee6b644749a0431a79fdfb29cb92bc76d885906307dc33df3d14df5b482e4af"
MEMBERSHIP_SHA256 = "1e9615b6c21b725b7fd40185170d877aee3481f3e7009e49e1385d581dadeff5"
WEIGHTS_SHA256 = "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"
TRAIN_ORDER_SEED = 53
MICROBATCH = 4
WINDOW = 4
CPU_THREADS = 4


class ScreenedBRISCDevelopment(BRISCDataset):
    """Use the original item loader with only the verified development paths."""

    def __init__(self, rows, manifest_sha256, input_size):
        root = DATA_ROOT.resolve()
        self.records = [(row, _data_path(root, row["relative_path"]), None) for row in rows]
        self.manifest_sha256 = manifest_sha256
        self.verify_hashes = True
        self.input_size = input_size


def screened_datasets(input_size):
    """Use the same R01 membership and order at either resolution."""
    membership = PRIOR / "membership.csv"
    if digest(membership) != MEMBERSHIP_SHA256:
        raise ValueError("Screened membership differs from the R01 protocol")
    rows = read_csv(membership)
    manifest, manifest_sha256 = _read_manifest(MANIFEST)
    if manifest_sha256 != MANIFEST_SHA256:
        raise ValueError("BRISC manifest differs from the R01 protocol")
    datasets = {}
    for split in DEVELOPMENT:
        wanted = [(row["sample_id"], row["label"]) for row in rows if row["split"] == split]
        keep = {sample_id for sample_id, _ in wanted}
        selected = [row for row in manifest if row["final_split"] == split and row["sample_id"] in keep]
        actual = [(row["sample_id"], row["class_label"]) for row in selected]
        if actual != wanted:
            raise ValueError(f"Unexpected R01 {split} membership, order or class mapping")
        datasets[split] = ScreenedBRISCDevelopment(selected, manifest_sha256, input_size)
    return datasets


def verify_inputs():
    frozen_path = "output/mri_final_working/src/tfbi_hqml/data.py"
    release = json.loads((ROOT / "research_release/final_v1/release.json").read_text(encoding="utf-8"))
    frozen_file = ROOT / frozen_path
    frozen_sha256 = digest(frozen_file)
    if frozen_sha256 != release["files_sha256"][frozen_path]:
        raise ValueError("Frozen preprocessing checksum differs from the release manifest")
    spec = importlib.util.spec_from_file_location("frozen_resolution_reference", frozen_file)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    pairs = zip(screened_datasets(224).items(), screened_datasets(384).items(), strict=True)
    results = {}
    for (split, baseline), (_, larger) in pairs:
        seconds = {224: 0.0, 384: 0.0}
        for index, (_, path, _) in enumerate(baseline.records):
            with Image.open(path) as image:
                reference, offset, size = frozen.prepare_slice(image)
                width, height = image.size
            start = perf_counter()
            small = baseline[index]
            seconds[224] += perf_counter() - start
            start = perf_counter()
            large = larger[index]
            seconds[384] += perf_counter() - start
            if not torch.equal(small["image"], reference) or small["content_box"].tolist() != [*offset, *size]:
                raise ValueError(f"224 tensor or content box differs for {small['sample_id']}")
            scale = 384 / max(width, height)
            w, h = (max(1, round(side * scale)) for side in (width, height))
            if (large["image"].shape != (3, 384, 384)
                    or large["content_box"].tolist() != [(384 - w) // 2, (384 - h) // 2, w, h]
                    or large["mask_available"] or large["mask"].shape != (1, 384, 384)
                    or (large["sample_id"], large["label"]) != (small["sample_id"], small["label"])):
                raise ValueError(f"384 geometry or paired input differs for {small['sample_id']}")
        results[split] = {"checked": len(baseline), "load_seconds": seconds}
    return {"manifest_sha256": MANIFEST_SHA256, "membership_sha256": MEMBERSHIP_SHA256,
            "frozen_reference_sha256": frozen_sha256, "class_order": list(CLASS_IDS),
            "pillow": pillow_version, "torch": torch.__version__, "splits": results}


def synthetic_item(input_size, label):
    """Supply repeatable normalized pixels with visible edges and padding."""
    import numpy as np

    pixels = np.random.default_rng(label).integers(0, 256, size=(326, 512), dtype=np.uint8)
    with io.BytesIO() as data:
        Image.fromarray(pixels).save(data, format="PNG")
        data.seek(0)
        with Image.open(data) as image:
            tensor, _, _ = prepare_slice(image, input_size=input_size)
    return {"image": tensor, "label": label}


def peak_process_memory():
    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile_usage", "peak_pagefile_usage",
            )
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong)
    memory = ProcessMemoryCounters()
    memory.cb = ctypes.sizeof(memory)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(memory), memory.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"peak_working_set_bytes": memory.peak_working_set,
            "peak_private_commit_bytes": memory.peak_pagefile_usage}


def initialized_pilot(device="cpu"):
    """Use the same verified ImageNet initialization and optimizer in both phases."""
    from tfbi_hqml.models import ResNetM1

    weights = Path(torch.hub.get_dir()) / "checkpoints/resnet50-11ad3fa6.pth"
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("ImageNet V2 weights differ from the R01 protocol")
    torch.manual_seed(TRAIN_ORDER_SEED)
    model = ResNetM1(pretrained=True, quantum=False).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder[-1].parameters(), "lr": 1e-5},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("encoder.")], "lr": 1e-3},
    ], weight_decay=1e-4)
    return model, optimizer


def benchmark(input_size):
    import torchvision

    from tfbi_hqml.train import train_epoch

    model, optimizer = initialized_pilot()
    items = [synthetic_item(input_size, label) for label in range(4)]
    window = DataLoader(items * WINDOW, batch_size=MICROBATCH, num_workers=0)
    timings = {}
    for stage, fine_tune in (("warmup", False), ("fine_tune", True)):
        model.train_stage(fine_tune=fine_tune)
        durations = []
        for _ in range(4):
            start = perf_counter()
            train_epoch(model, window, optimizer, torch.device("cpu"), {"enabled": False}, WINDOW)
            durations.append(perf_counter() - start)
        timings[stage] = durations[1:]
        if not all(p.grad is not None and torch.isfinite(p.grad).all().item()
                   for p in model.parameters() if p.requires_grad):
            raise ValueError(f"Missing or nonfinite synthetic gradients in {stage}")
        print(f"{input_size} {stage} median {median(timings[stage]):.3f} s/window", flush=True)
    partial = DataLoader(items[:3], batch_size=MICROBATCH, num_workers=0)
    train_epoch(model, partial, optimizer, torch.device("cpu"), {"enabled": False}, WINDOW)

    model.eval()
    tensor = next(iter(window))["image"]
    durations = []
    with torch.inference_mode():
        for _ in range(6):
            start = perf_counter()
            logits = model(tensor)
            durations.append(perf_counter() - start)
            if logits.shape != (MICROBATCH, len(CLASS_IDS)) or not torch.isfinite(logits).all().item():
                raise ValueError("Unexpected or nonfinite synthetic inference output")
    timings["validation"] = durations[1:]
    model_bytes = sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values())
    return {"input_size": input_size, "torch_threads": torch.get_num_threads(),
            "microbatch": MICROBATCH, "window_microbatches": WINDOW,
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "weights_sha256": WEIGHTS_SHA256, "synthetic_logits_and_gradients_finite": True,
            "model_state_bytes": model_bytes,
            "timings_seconds": timings, **peak_process_memory()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "224", "384"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1 if args.mode == "verify" else CPU_THREADS)
    torch.set_num_interop_threads(1)
    result = verify_inputs() if args.mode == "verify" else benchmark(int(args.mode))
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
