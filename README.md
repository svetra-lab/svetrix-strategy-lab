# svetrix-strategy-lab

The research zone of Svetrix: hypotheses, pre-registered experiment configs, a run registry that counts every trial, run manifests and candidate strategies. This is the only repository a research agent may write to.

> **The `main` branch of this repository is not trusted.** Anything here, including code, configs and reports, may have been written by an agent. Nothing flows from here into `svetrix-core` automatically. The owner reviews a diff on their own machine and imports it by an owner-authored commit.

- **Status:** Phase 1: hypothesis and experiment formats, trial registry, run manifests and a reproduce command, proven on a trivial experiment.
- **Depends on:** pinned releases of `svetrix-core` (and later `svetrix-options-engine`).
- **No order path:** nothing here places or can place an order. No broker or deployment credential belongs here.
- **Specification:** `svetrix-docs/repository-specifications/svetrix-strategy-lab.md` in the owner's documentation vault (Quant-Journal).
- **Licence:** MIT, see [LICENSE](LICENSE). The repository is private (owner decision), so the licence matters only if it is ever shared.

## Repository rules
This repository is private (owner decision, 2026-11-28), but the rules below stay in force in case it is ever shared. It must never contain secrets, tokens, account details, real P&L, or recorded market or broker data. A local pre-commit hook (`.githooks/`, enabled by `scripts/setup-dev.sh`) enforces this. Everything an agent writes here is world-readable, including failed experiments.

## Using it
```sh
uv run svetrix-lab hypothesis register examples/H-000-smoke.yaml
uv run svetrix-lab run examples/E-000-smoke.yaml
uv run svetrix-lab reproduce runs/<run_id>
uv run svetrix-lab trials H-000
```
See [DEVELOPMENT.md](DEVELOPMENT.md) for setup and [docs/experiment-formats.md](docs/experiment-formats.md) for the file formats.
