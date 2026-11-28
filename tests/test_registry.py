import pytest

from svetrix_lab.formats import load_hypothesis
from svetrix_lab.registry import Registry, RegistryError


@pytest.fixture
def registry(tmp_path, workspace):
    reg = Registry(tmp_path / "r.sqlite")
    reg.register_hypothesis(load_hypothesis(workspace / "H-001.yaml"))
    return reg


def test_trials_are_numbered_in_order(registry):
    assert registry.start_trial("H-001", "R-1") == 1
    assert registry.start_trial("H-001", "R-2") == 2
    assert registry.trial_count("H-001") == 2


def test_abandoned_and_failed_trials_still_count(registry):
    registry.start_trial("H-001", "R-1")  # never finished: simulates a crash
    registry.start_trial("H-001", "R-2")
    registry.finish_trial("R-2", completed=False, result_hash=None)
    registry.start_trial("H-001", "R-3")
    registry.finish_trial("R-3", completed=True, result_hash="sha256:" + "0" * 64)
    assert registry.trial_count("H-001") == 3
    statuses = [t["status"] for t in registry.trials("H-001")]
    assert statuses == ["started", "failed", "completed"]


def test_unregistered_hypothesis_cannot_start_a_trial(registry):
    with pytest.raises(RegistryError, match="not registered"):
        registry.start_trial("H-999", "R-1")
    assert registry.trial_count("H-999") == 0


def test_registered_hypothesis_cannot_be_edited(registry, workspace):
    p = workspace / "H-001.yaml"
    assert registry.register_hypothesis(load_hypothesis(p)) is False  # identical file
    p.write_text(p.read_text().replace("statement: s", "statement: changed after seeing data"))
    with pytest.raises(RegistryError, match="cannot be edited"):
        registry.register_hypothesis(load_hypothesis(p))


def test_duplicate_run_id_is_rejected(registry):
    registry.start_trial("H-001", "R-1")
    with pytest.raises(Exception):  # noqa: B017 - sqlite IntegrityError
        registry.start_trial("H-001", "R-1")
    assert registry.trial_count("H-001") == 1


def test_cannot_finish_a_trial_twice(registry):
    registry.start_trial("H-001", "R-1")
    registry.finish_trial("R-1", completed=True, result_hash="sha256:" + "0" * 64)
    with pytest.raises(RegistryError):
        registry.finish_trial("R-1", completed=False, result_hash=None)


def test_registry_persists_across_connections(tmp_path, registry):
    registry.start_trial("H-001", "R-1")
    assert Registry(tmp_path / "r.sqlite").trial_count("H-001") == 1
