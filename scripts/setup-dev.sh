#!/bin/sh
# One-time developer setup: enable the repository's git hooks and sync pinned dependencies.
set -eu
cd "$(git rev-parse --show-toplevel)"
git config core.hooksPath .githooks
uv sync --frozen
echo "ready: hooks enabled, environment synced from uv.lock"
