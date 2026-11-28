import json

import pytest
from svetrix_core.common.manifest import RunManifest

from svetrix_lab import experiments
from svetrix_lab.formats import load_hypothesis
from svetrix_lab.registry import Registry
from svetrix_lab.runner import INPUTS, MANIFEST, reproduce, run_experiment
from tests.conftest import GIT_INFO


@pytest.fixture
def env(tmp_path, workspace):
    reg = Registry(tmp_path / "r.sqlite")
    reg.register_hypothesis(load_hypothesis(workspace / "H-001.yaml"))
    return reg, workspace, tmp_path / "runs"


def go(env):
    reg, ws, runs = env
    return run_experiment(
        ws / "E-001.yaml", registry=reg, runs_dir=runs, repo_root=ws, git_info=GIT_INFO
    )


def test_run_writes_a_valid_manifest_and_counts_the_trial(env):
    manifest = go(env)
    reg, _, runs = env
    stored = RunManifest.read(runs / manifest.run_id / MANIFEST)
    assert stored == manifest and manifest.trial_counter == 1
    assert manifest.git_sha == GIT_INFO[0] and manifest.dirty is False
    assert reg.trial_count("H-001") == 1


def test_a_trivial_experiment_reproduces_exactly(env):
    manifest = go(env)
    _, _, runs = env
    report = reproduce(runs / manifest.run_id)
    assert report.ok and all(report.checks.values())


def test_same_seed_and_data_give_the_same_result_hash_in_a_second_trial(env):
    first, second = go(env), go(env)
    assert first.run_id != second.run_id
    assert first.result_hash == second.result_hash
    assert (first.trial_counter, second.trial_counter) == (1, 2)


def test_changed_data_is_detected_on_reproduce(env):
    manifest = go(env)
    _, ws, runs = env
    (ws / "snapshot" / "values.txt").write_text("9 9 9 9\n")
    report = reproduce(runs / manifest.run_id)
    assert not report.ok and report.checks == {"config_hash": True, "data_snapshot_hash": False}


def test_changed_config_record_is_detected(env):
    manifest = go(env)
    _, _, runs = env
    inputs = runs / manifest.run_id / INPUTS
    data = json.loads(inputs.read_text())
    data["config"]["seed"] = 8
    inputs.write_text(json.dumps(data))
    assert not reproduce(runs / manifest.run_id).ok


def test_edited_result_in_the_manifest_is_refused(env):
    manifest = go(env)
    _, _, runs = env
    path = runs / manifest.run_id / MANIFEST
    data = json.loads(path.read_text())
    data["metrics"]["mean"] = 99.0
    path.write_text(json.dumps(data))
    with pytest.raises(Exception, match="result_hash"):
        reproduce(runs / manifest.run_id)


def test_a_different_seed_changes_the_outcome(env):
    first = go(env)
    _, ws, _ = env
    cfg = ws / "E-001.yaml"
    cfg.write_text(cfg.read_text().replace("seed: 7", "seed: 8"))
    assert go(env).result_hash != first.result_hash


def test_a_failing_experiment_is_counted_as_failed_and_leaves_no_manifest(env, monkeypatch):
    reg, ws, runs = env

    def boom(params, seed, snapshot):
        raise RuntimeError("experiment crashed")

    monkeypatch.setitem(experiments.EXPERIMENTS, "trivial_mean", boom)
    with pytest.raises(RuntimeError):
        go(env)
    assert reg.trial_count("H-001") == 1
    assert reg.trials("H-001")[0]["status"] == "failed"
    assert not runs.exists() or not any(runs.iterdir())


def test_unregistered_hypothesis_is_refused_without_a_trial(tmp_path, workspace):
    reg = Registry(tmp_path / "r.sqlite")
    with pytest.raises(Exception, match="not registered"):
        run_experiment(
            workspace / "E-001.yaml",
            registry=reg,
            runs_dir=tmp_path / "runs",
            repo_root=workspace,
            git_info=GIT_INFO,
        )
    assert reg.trial_count("H-001") == 0


def test_unknown_experiment_name_is_refused_before_counting(env):
    reg, ws, _ = env
    cfg = ws / "E-001.yaml"
    cfg.write_text(cfg.read_text().replace("trivial_mean", "does_not_exist"))
    with pytest.raises(Exception, match="unknown experiment"):
        go(env)
    assert reg.trial_count("H-001") == 0
