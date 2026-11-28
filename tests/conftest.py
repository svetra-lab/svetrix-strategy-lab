import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
GIT_INFO = ("c" * 40, False)

HYPOTHESIS = """\
id: H-001
statement: s
mechanism: m
metric: mean
test: t
min_sample: 8
data_split: none
expected_sign: none
"""

CONFIG = """\
hypothesis_id: H-001
experiment: trivial_mean
seed: 7
params:
  bootstrap: 50
data_snapshot: snapshot
cost_model_version: none
"""


@pytest.fixture
def workspace(tmp_path):
    """A folder holding a hypothesis, an experiment config and a private copy of the snapshot."""
    shutil.copytree(FIXTURES / "snapshot", tmp_path / "snapshot")
    (tmp_path / "H-001.yaml").write_text(HYPOTHESIS)
    (tmp_path / "E-001.yaml").write_text(CONFIG)
    return tmp_path
