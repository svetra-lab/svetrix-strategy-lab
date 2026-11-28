# Experiment formats

All files are YAML **data**, read with a safe loader and checked against a closed set of keys. A config chooses an experiment *by name* from the table in `src/svetrix_lab/experiments.py`. It cannot contain code.

## Hypothesis (`H-xxx.yaml`)
Written before any data is touched. Registered once; a registered hypothesis cannot be edited (a changed file is refused, and the author registers a new id).

| Key | Meaning |
|---|---|
| `id` | `H-` and three digits |
| `statement` | The claim |
| `mechanism` | Why it should hold |
| `metric` | What is measured |
| `test` | How it is judged |
| `min_sample` | Smallest sample that counts as evidence |
| `data_split` | Which periods are in-sample and which are held out |
| `expected_sign` | `positive`, `negative` or `none` |

## Experiment config (`E-xxx.yaml`)
| Key | Meaning |
|---|---|
| `hypothesis_id` | A registered hypothesis |
| `experiment` | A name from the experiment table |
| `seed` | Integer seed |
| `params` | Mapping of parameters for that experiment |
| `data_snapshot` | Folder of data, relative to the config file. Hashed by contents |
| `cost_model_version` | Version of the cost model used, or `none` |

## What a run writes
`runs/<run_id>/manifest.json` (git SHA, dirty flag, config hash, data snapshot hash, seed, cost model version, times, trade count, metrics, **trial counter**, environment, result hash), `config`/`snapshot_path` in `inputs.json`. `runs/` and the registry database are git-ignored.

## Trial counting
A trial is recorded before it runs. Failed and abandoned trials stay in the count, because the count is the denominator for multiple-testing corrections.

## Reproduce
`svetrix-lab reproduce runs/<run_id>` checks the manifest's own integrity, re-hashes the config and the data, re-runs the experiment with the recorded seed, and compares the outcome hash. It writes nothing and is not a new trial.
