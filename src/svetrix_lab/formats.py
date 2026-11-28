"""Hypothesis and experiment-config formats. Both are YAML *data*, loaded with ``safe_load``.

A config can name an experiment but can never contain code: it is parsed, validated against a
closed set of keys, and only then used. This keeps loading a file from being code execution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from svetrix_core.common.errors import SvetrixError
from svetrix_core.common.hashing import hash_file

_HYPOTHESIS_ID = re.compile(r"^H-\d{3}$")
_SIGNS = {"positive", "negative", "none"}


class FormatError(SvetrixError):
    """A hypothesis or experiment file is malformed."""


def _load_mapping(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FormatError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise FormatError(f"{path} must contain a mapping")
    return raw


def _check_keys(raw: dict[str, Any], required: set[str], optional: set[str], what: str) -> None:
    missing = required - set(raw)
    extra = set(raw) - required - optional
    if missing:
        raise FormatError(f"{what}: missing keys {sorted(missing)}")
    if extra:
        raise FormatError(f"{what}: unknown keys {sorted(extra)}")


@dataclass(frozen=True)
class Hypothesis:
    """A hypothesis written before testing (statement, mechanism, metric, test, sample, split)."""

    id: str
    statement: str
    mechanism: str
    metric: str
    test: str
    min_sample: int
    data_split: str
    expected_sign: str
    file_hash: str


def load_hypothesis(path: str | Path) -> Hypothesis:
    p = Path(path)
    raw = _load_mapping(p)
    keys = {"id", "statement", "mechanism", "metric", "test", "min_sample", "data_split"}
    _check_keys(raw, keys | {"expected_sign"}, set(), "hypothesis")
    if not isinstance(raw["id"], str) or not _HYPOTHESIS_ID.match(raw["id"]):
        raise FormatError("hypothesis id must look like H-001")
    for key in ("statement", "mechanism", "metric", "test", "data_split"):
        if not isinstance(raw[key], str) or not raw[key].strip():
            raise FormatError(f"hypothesis {key} must be a non-empty string")
    ms = raw["min_sample"]
    if isinstance(ms, bool) or not isinstance(ms, int) or ms < 1:
        raise FormatError("hypothesis min_sample must be a positive integer")
    if raw["expected_sign"] not in _SIGNS:
        raise FormatError(f"hypothesis expected_sign must be one of {sorted(_SIGNS)}")
    return Hypothesis(file_hash=hash_file(p), **raw)


@dataclass(frozen=True)
class ExperimentConfig:
    """What to run. ``data_snapshot`` is resolved relative to the config file's folder."""

    hypothesis_id: str
    experiment: str
    seed: int
    params: dict[str, Any]
    data_snapshot: str
    cost_model_version: str

    def as_mapping(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "experiment": self.experiment,
            "seed": self.seed,
            "params": self.params,
            "data_snapshot": self.data_snapshot,
            "cost_model_version": self.cost_model_version,
        }


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = _load_mapping(Path(path))
    keys = {
        "hypothesis_id",
        "experiment",
        "seed",
        "params",
        "data_snapshot",
        "cost_model_version",
    }
    _check_keys(raw, keys, set(), "experiment config")
    if not isinstance(raw["hypothesis_id"], str) or not _HYPOTHESIS_ID.match(raw["hypothesis_id"]):
        raise FormatError("experiment config hypothesis_id must look like H-001")
    for key in ("experiment", "data_snapshot", "cost_model_version"):
        if not isinstance(raw[key], str) or not raw[key].strip():
            raise FormatError(f"experiment config {key} must be a non-empty string")
    if isinstance(raw["seed"], bool) or not isinstance(raw["seed"], int):
        raise FormatError("experiment config seed must be an integer")
    if not isinstance(raw["params"], dict):
        raise FormatError("experiment config params must be a mapping")
    return ExperimentConfig(**raw)
