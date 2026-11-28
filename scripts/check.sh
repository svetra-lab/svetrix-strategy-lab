#!/bin/sh
# Local checks. Runs on the owner's machine, never in agent-editable CI (see security notes).
set -eu
cd "$(git rev-parse --show-toplevel)"
uv sync --frozen
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
# Dependency audit against the locked set (needs network).
uv export --frozen --all-groups --no-emit-project --no-hashes -o /tmp/svetrix-audit-requirements.txt >/dev/null
uvx pip-audit -r /tmp/svetrix-audit-requirements.txt --no-deps --disable-pip
echo "all checks passed"
