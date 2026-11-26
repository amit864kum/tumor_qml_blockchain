"""Shared provenance helpers for post-study research extensions."""

import csv
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def exclusive_lock(path):
    """Hold an OS lock; a crash releases it without leaving a stale PID gate."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if not path.stat().st_size:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another runner holds " + str(path)) from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_selected_model(checkpoint, selection, manifest):
    """Require a checkpoint already frozen for the completed minimum study."""
    import torch
    from .models import ResNetM1
    from .train import QUANTUM_VARIANTS

    record = json.loads(Path(selection).read_text(encoding="utf-8"))
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    tag = state["variant"].replace("-", "_")
    run_id = f'{state["backbone"]}_{tag}_seed{state["seed"]}'
    if (record["checkpoint_sha256_by_run"].get(run_id) != digest(checkpoint)
            or record["manifest_sha256"] != digest(manifest)
            or any(state[k] != record[k] for k in ("manifest_sha256", "config_sha256"))):
        raise ValueError("Checkpoint or manifest differs from the frozen study")
    model = ResNetM1(pretrained=False, backbone=state["backbone"],
                     quantum=state["variant"] in QUANTUM_VARIANTS)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, run_id
