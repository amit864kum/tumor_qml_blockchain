"""Copy the allowlisted local runtime into an unused research release directory."""

import argparse
from pathlib import Path
from shutil import copyfile

from launch import HERE, ROOT, release_files, verify_files


RELEASE_FILES = (
    "build.py", "launch.py", "release.json", "verify_browser.py", "verify_final_browser.cjs",
    "tests/test_release.py",
)
DOCS = (
    "final_project_feature_completion.md", "final_project_implementation_audit.md",
    "final_project_test_results.md", "final_project_demo_guide.md",
    "final_project_release_guide.md", "final_project_remaining_tasks.md",
)


def build(destination):
    files = release_files()
    verify_files(files)
    selected = (*files, *(str(HERE.relative_to(ROOT) / name) for name in RELEASE_FILES),
                *(f"docs/{name}" for name in DOCS))
    for relative in selected:
        if not (ROOT / relative).is_file():
            raise FileNotFoundError(ROOT / relative)
    destination.mkdir(parents=True, exist_ok=False)
    for relative in selected:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / relative, target)
    print(f"Built {len(set(selected))} allowlisted files in {destination.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
