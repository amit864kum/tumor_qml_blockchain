import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "experiments/launch_research_app_20261128.py"


def test_verified_source_wins_from_foreign_directory(tmp_path):
    shadow = tmp_path / "tfbi_hqml"
    shadow.mkdir()
    (shadow / "__init__.py").write_text('raise AssertionError("foreign package imported")\n')
    result = subprocess.run([sys.executable, str(LAUNCHER), "--verify-only"], cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True, timeout=120, check=True)
    status = json.loads(result.stdout.splitlines()[-1])
    assert Path(status["module_path"]) == ROOT / "output/mri_final_working/src/tfbi_hqml/mri_app.py"
    freeze = json.loads((ROOT / "output/mri_final_working/reproducibility/mri_research_freeze.json").read_text())
    app = freeze["installed_application"]
    assert status["run_id"] == app["run_id"]
    assert status["threshold"] == app["threshold"]
    assert status["checkpoint_sha256"] == freeze["file_sha256"][app["checkpoint"]]
    assert status["policy_sha256"] == freeze["file_sha256"][app["policy_file"]]
    assert status["matches_frozen_checkpoint"] and status["matches_frozen_policy"]


def test_preloaded_root_package_fails_closed():
    code = ("import runpy, tfbi_hqml; "
            "runpy.run_path(__import__('sys').argv[1])['import_verified_app']()")
    result = subprocess.run([sys.executable, "-c", code, str(LAUNCHER)], cwd=ROOT,
                            env={**os.environ, "PYTHONPATH": str(ROOT / 'src'), "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    assert "Foreign package already loaded: tfbi_hqml" in result.stderr
