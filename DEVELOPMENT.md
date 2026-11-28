# Development

Requirements: macOS or Linux, [uv](https://docs.astral.sh/uv/), [gitleaks](https://github.com/gitleaks/gitleaks).

```sh
git clone https://github.com/svetra-lab/svetrix-strategy-lab.git
cd svetrix-strategy-lab
./scripts/setup-dev.sh     # enables .githooks and installs the pinned environment from uv.lock
./scripts/check.sh         # ruff, pytest and a dependency audit
```

- Dependencies are pinned in `uv.lock`. Update with `uv lock --upgrade` and review the diff.
- Checks run on the owner's machine. There is deliberately no CI workflow, because a workflow stored in a repository can be edited by anyone with write access to it.
- Releases are signed git tags (`v0.1.0`). Consumers pin a tag.
- Commits are signed and authored by the owner.
- `svetrix-core` is pinned to a signed release tag in `pyproject.toml` and locked in `uv.lock`. To take a new core release, change the tag, run `uv lock`, and review the diff.
- Because the agent may write here, never run code from a branch you have not read. Experiment configs are data (see [docs/experiment-formats.md](docs/experiment-formats.md)).
