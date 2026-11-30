"""Fail-closed release verification and loopback route parity."""

import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import Mock

import pytest
import torch

from research_release.final_v1 import launch


def test_missing_or_changed_asset_prevents_startup(tmp_path, monkeypatch):
    path = tmp_path / "asset"
    path.write_bytes(b"verified original")
    expected = {path.name: launch.digest(path)}
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    launch.verify_files(expected)
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Missing or changed"):
        launch.verify_files(expected)
    path.unlink()
    with pytest.raises(RuntimeError, match="Missing or changed"):
        launch.verify_files(expected)


def test_final_notice_and_rejection_use_the_guard(monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(launch.ROOT / "experiments"))
    from launch_research_app_20261128 import import_verified_app

    frozen = import_verified_app()
    from research_staging.mri_input_v1 import fixtures, server

    assert Path(frozen.__file__).parent == launch.ROOT / "output/mri_final_working/src/tfbi_hqml"
    model = Mock(return_value=torch.tensor([[0.0, 0.0, 0.0, 5.0]]))
    runtime = {"app_release": launch.BUILD_ID, "input_guard": 1,
               "frozen_module_path": frozen.__file__}
    source = launch.ROOT / "output/mri_final_working/data/clinical_knowledge_base/medicine_reference.json"
    policy = {"temperature": 0.6371225080051024, "threshold": 0.6886108776539789}
    with launch.create_server(server, model, runtime, source, policy, None, 0) as listener:
        serving = Thread(target=listener.serve_forever, daemon=True)
        serving.start()
        base = f"http://127.0.0.1:{listener.server_port}"
        try:
            with urlopen(base + "/", timeout=5) as response:
                assert launch.NOTICE in response.read().decode()
            blank = next(fixtures.invalid_cases())[1]
            headers = {"Content-Type": "application/octet-stream"}
            with pytest.raises(HTTPError) as failure:
                urlopen(Request(base + "/predict", blank, headers), timeout=5)
            with failure.value as error:
                assert error.code == 422
                body = json.load(error)
                assert body.keys() == {"state", "error_code", "error"}
                assert body["error_code"] == "constant_image"
            model.assert_not_called()
            valid = fixtures.encoded(fixtures.supported_pattern())
            with urlopen(Request(base + "/predict", valid, headers), timeout=5) as response:
                result = json.load(response)
            expected = frozen.predict(model, valid, policy=policy)
            assert result["scores"] == expected["scores"]
            assert result["abstained"] == expected["abstained"]
            assert result["score_threshold"] == expected["score_threshold"]
        finally:
            listener.shutdown()
            serving.join()
