from pathlib import Path

import pytest

from svetrix_lab.formats import load_hypothesis

FILES = sorted((Path(__file__).parent.parent / "hypotheses").glob("H-*.yaml"))


def test_hypothesis_folder_is_not_empty():
    assert FILES


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_every_committed_hypothesis_is_valid_and_named_by_its_id(path):
    hypothesis = load_hypothesis(path)
    assert path.name == f"{hypothesis.id}.yaml"
    assert hypothesis.expected_sign in {"positive", "negative"}
    assert "ADR-010" in hypothesis.data_split
