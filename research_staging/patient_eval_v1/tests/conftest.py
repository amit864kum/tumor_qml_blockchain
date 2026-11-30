import pytest

from research_staging.patient_eval_v1.fixtures import create_bundle
from research_staging.patient_eval_v1.schema import Bundle


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "bundle"
    create_bundle(root)
    return Bundle(root)
