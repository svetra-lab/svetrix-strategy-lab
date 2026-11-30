"""Run an experiment and write its manifest. Reproduce a run from its manifest.

A trial is registered *before* the experiment runs, so a crash or an exception still counts. The
manifest is written only for a completed run. ``reproduce`` re-runs from the recorded inputs and
compares the outcome hash. It never writes to the registry, because it is a check, not a new trial.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from svetrix_core.common.environment import capture_environment, git_state
from svetrix_core.common.errors import SvetrixError
from svetrix_core.common.hashing import canonical_json, hash_config, hash_file, hash_snapshot
from svetrix_core.common.manifest import RunManifest, compute_result_hash, new_run_id

from svetrix_lab.experiments import get_experiment
from svetrix_lab.formats import load_experiment_config
from svetrix_lab.registry import Registry

MANIFEST = "manifest.json"
INPUTS = "inputs.json"


class RunError(SvetrixError):
    """A run could not be started or finished."""


def resolve_snapshot(config_file: Path, data_snapshot: str) -> Path:
    """A snapshot path is relative to the config file, or starts with ``~`` for the owner's home.

    The home form lets a committed config point at data kept outside every repository.
    """
    if data_snapshot.startswith("~"):
        return Path(data_snapshot).expanduser().resolve()
    return (config_file.parent / data_snapshot).resolve()


def run_experiment(
    config_path: str | Path,
    *,
    registry: Registry,
    runs_dir: str | Path,
    repo_root: str | Path,
    git_info: tuple[str, bool] | None = None,
) -> RunManifest:
    """Run one experiment from a config file and return its manifest."""
    config_file = Path(config_path)
    cfg = load_experiment_config(config_file)
    snapshot = resolve_snapshot(config_file, cfg.data_snapshot)
    snapshot_hash = hash_snapshot(snapshot)
    experiment = get_experiment(cfg.experiment)
    sha, dirty = git_info if git_info is not None else git_state(repo_root)
    lock = Path(repo_root) / "uv.lock"
    environment = capture_environment(hash_file(lock) if lock.is_file() else None)
    mapping = cfg.as_mapping()

    run_id = new_run_id()
    trial = registry.start_trial(cfg.hypothesis_id, run_id)
    started = datetime.now(UTC)
    try:
        result = experiment(dict(cfg.params), cfg.seed, snapshot)
        manifest = RunManifest.create(
            run_id=run_id,
            hypothesis_id=cfg.hypothesis_id,
            git_sha=sha,
            dirty=dirty,
            config_hash=hash_config(mapping),
            data_snapshot_hash=snapshot_hash,
            seed=cfg.seed,
            cost_model_version=cfg.cost_model_version,
            started_at=started,
            finished_at=datetime.now(UTC),
            trade_count=result.trade_count,
            metrics=result.metrics,
            trial_counter=trial,
            environment=environment,
        )
        run_dir = Path(runs_dir) / run_id
        run_dir.mkdir(parents=True)
        manifest.write(run_dir / MANIFEST)
        inputs = {"config": mapping, "snapshot_path": str(snapshot)}
        (run_dir / INPUTS).write_bytes(canonical_json(inputs) + b"\n")
    except BaseException:
        registry.finish_trial(run_id, completed=False, result_hash=None)
        raise
    registry.finish_trial(run_id, completed=True, result_hash=manifest.result_hash)
    return manifest


@dataclass(frozen=True)
class ReproduceReport:
    ok: bool
    checks: dict[str, bool]
    detail: str


def reproduce(
    run_dir: str | Path, *, snapshot_override: str | Path | None = None
) -> ReproduceReport:
    """Re-run a recorded experiment and check that every input and the outcome are identical."""
    base = Path(run_dir)
    manifest = RunManifest.read(base / MANIFEST)  # also checks the manifest's own integrity
    inputs = json.loads((base / INPUTS).read_text(encoding="utf-8"))
    config = inputs["config"]
    checks = {"config_hash": hash_config(config) == manifest.config_hash}
    if not checks["config_hash"]:
        return ReproduceReport(False, checks, "recorded config does not match the manifest")

    snapshot = Path(snapshot_override or inputs["snapshot_path"])
    checks["data_snapshot_hash"] = hash_snapshot(snapshot) == manifest.data_snapshot_hash
    if not checks["data_snapshot_hash"]:
        return ReproduceReport(False, checks, "the data snapshot differs from the recorded one")

    experiment = get_experiment(config["experiment"])
    result = experiment(dict(config["params"]), manifest.seed, snapshot)
    again = compute_result_hash(result.metrics, result.trade_count)
    checks["result_hash"] = again == manifest.result_hash
    detail = "identical outcome" if checks["result_hash"] else "outcome differs from the manifest"
    return ReproduceReport(all(checks.values()), checks, detail)
