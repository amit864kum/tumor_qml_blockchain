"""Execute the completed study's exact evaluator source with package-relative imports."""

import importlib.util
import json
from pathlib import Path
import hashlib


def main():
    source = Path("data/e03/frozen_evaluate.py")
    record = json.loads(Path("data/manifests/test_selection_record.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != record["evaluator_sha256"]:
        raise ValueError("Completed-study evaluator source changed")
    spec = importlib.util.spec_from_file_location("tfbi_hqml.frozen_evaluate", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()
