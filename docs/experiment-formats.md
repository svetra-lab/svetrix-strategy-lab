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
| `data_snapshot` | Folder of data, relative to the config file, or starting with `~` for a folder under the owner's home (data kept outside every repository). Hashed by contents |
| `cost_model_version` | Version of the cost model used, or `none` |

## What a run writes
`runs/<run_id>/manifest.json` (git SHA, dirty flag, config hash, data snapshot hash, seed, cost model version, times, trade count, metrics, **trial counter**, environment, result hash), `config`/`snapshot_path` in `inputs.json`. `runs/` and the registry database are git-ignored.

## Trial counting
A trial is recorded before it runs. Failed and abandoned trials stay in the count, because the count is the denominator for multiple-testing corrections.

## Reproduce
`svetrix-lab reproduce runs/<run_id>` checks the manifest's own integrity, re-hashes the config and the data, re-runs the experiment with the recorded seed, and compares the outcome hash. It writes nothing and is not a new trial.

## Experiment `vix_variance_premium` (H-012)
Reads the index store written by `svetrix-data load-indices` (`data_snapshot: ~/svetrix-data/store/index_daily`). Descriptive: it makes no trading claim. Configs: `experiments/E-012-a.yaml` (score `vix_percentile_252`) and `E-012-b.yaml` (score `vix_minus_rv10`). Each run is one trial, so H-012 has exactly 2 trials if each config runs once.

| Param | Meaning |
|---|---|
| `score` | `vix_percentile_252` (rank of India VIX among the last 252 clean closes) or `vix_minus_rv10` (India VIX minus 10-day realised volatility) |
| `block` | Bootstrap block length in decision days, default 5 (covers the 5-day overlap) |
| `n_boot` | Bootstrap resamples, default 2000 |
| `tail_trim` | Share of largest forward-variance days dropped in the tail check, default 0.05 |

**Fixed in code, not in params:**
- **Windows (ADR-010):** develop 2021-01-01 to 2025-06-30, validate 2025-07-01 to 2025-12-31. The hold-out cannot be selected, and no row after 2025-12-31 is read.
- **Purge:** a decision belongs to a window only if its whole 5-day forward window ends inside it.
- **Decision days:** NIFTY trading days with a clean VIX close. A missing or quarantined VIX day (2021-02-12, 2021-03-30, the Saturday session 2024-03-02) is skipped, never filled.
- **Premium:** VIX squared minus the realised variance of the next 5 trading days, as 252 over 5 times the sum of squared daily log returns, times 10,000, so both sides are in percent squared.
- **Terciles:** cut on the develop decisions and applied unchanged to validation.
- **Failure conditions (all must hold for a window to pass):** bottom, middle, top means rise in that order; the bootstrap interval of top minus bottom has its lower end above zero; top minus bottom stays above zero with the 5% largest forward-variance days removed; and it stays above zero when terciles come from the score one day earlier. The run passes only if develop and validate both pass.

The metrics list both windows. A pass says the premium varies with state in this sample. It does not justify a trade. The secondary vertical-spread check in the hypothesis needs the cost model and is a separate experiment.

## Experiment `vix_average_premium` (H-001)
Descriptive: does India VIX squared exceed the realised variance of the next 21 trading days on average? Not a profit claim, because variance points are not rupees after costs, margin and exits. Config: `experiments/E-001.yaml`. One run is the single registered trial.

| Param | Meaning |
|---|---|
| `block` | Bootstrap block length in decision days, default 21 (covers the overlap of the 21-day windows) |
| `n_boot` | Bootstrap resamples, default 2000 |
| `tail_share` | Share of the lowest gaps averaged as the left tail, default 0.05 |

Fixed in code: the ADR-010 windows, the hold-out guard, the purge and the skip of days with no clean VIX close, exactly as for `vix_variance_premium`. Gap is VIX squared minus 252 over 21 times the sum of the next 21 squared daily log returns, times 10,000.

**Failure conditions (all three must hold to pass):** the develop interval's lower end is above zero; the mean is positive in at least 4 of the 5 develop calendar years (2021 to 2025); the validation mean is above zero. The validation interval is reported but not required to exclude zero, since validation holds about 100 decisions. A statistic that does not exist is recorded as the text `undefined`. Also reported, not used to decide: median, share of negative days, left-tail mean, mean gap in volatility points, and the mean by year.

## Experiment `weekly_iron_condor` (H-003)
A weekly NIFTY iron condor held to expiry, net of an assumed spread and every statutory charge. Configs: `experiments/E-003-a.yaml` (50-point wings) and `E-003-b.yaml` (100-point wings). Each run is one trial, so H-003 has 2 trials if each runs once.

| Param | Meaning |
|---|---|
| `wing` | 50 or 100 points |
| `n_boot` | Bootstrap resamples, default 2000 |
| `delay_stress` | Also report the result with fills one bar later, default true. Reported, not used to decide |

Fixed in code, as registered: entry on the first recorded session before expiry, decided at the close of the 09:20 IST bar and filled at the next bar's open; short strikes 1.25 times the at-the-money straddle from the put-call-parity forward; fills at the open plus the assumed half-spread, never a high or low; hold to expiry and settle against the expiry-day NIFTY 50 close; core cost model per order plus an exercise charge on an in-the-money long leg; one lot normalised to 65 units.

**Passes only if all three hold:** the evaluation harness passes on develop (mean and median net above zero at the assumed spread and at a spread 20% worse), the bootstrap interval for the mean has its lower end above zero (block 4 weeks), and the validation mean is above zero. A report always carries `costs_verified` and `spread_is_assumed`. Costs are `false` while any rate row in the core table is not verified against a primary source (ADR-012), and the result must then not be called net of verified costs.

**It never raises on the data.** A missing leg, an expiry with no settlement close or a thin sample becomes a counted skip or a failed verdict, because a raise would count as a trial. Bad parameters or an unreadable snapshot are caught by `svetrix-lab preflight <config>`, which counts nothing.

## Experiment `expiry_day_structures` (H-007)
Expiry-day defined-risk structures on regular Thursday NIFTY expiries, net of an assumed spread and every statutory charge. Configs: `experiments/E-007-a.yaml` (arm S, a short iron butterfly with 100-point wings) and `E-007-b.yaml` (arm L, a long at-the-money straddle). Each run is one trial, so H-007 has exactly 2 trials if each config runs once.

| Param | Meaning |
|---|---|
| `arm` | `S` or `L` |
| `n_boot` | Bootstrap resamples, default 2000 |
| `delay_stress` | Also report the result with fills one bar later, default true. Reported, not used to decide |

Fixed in code, as registered: entry on the expiry day itself, decided at the close of the 09:20 IST bar and filled at the next bar's open; the at-the-money strike is the listed strike nearest the forward (the lower on a tie); costs, spread and 65-unit normalisation as H-003. Only the expiry day's own candle file is read; the sessions before it are not. The universe is Thursday expiries from 2021-01-01 to 2025-08-28 (an expiry on another weekday is a counted skip `not_thursday`), the gate is the develop window (to 2025-06-30), the Thursday expiries of Jul to Aug 2025 are reported as `validate_thursday` and not judged, and the Tuesday expiries from 2025-09-02 are reported as `tuesday_regime` and never pooled.

**Passes only if all three hold:** the evaluation harness passes on develop (mean and median net above zero at the assumed spread and at a spread 20% worse), the bootstrap interval for the mean has its lower end above zero, and the mean at the assumed spread is above zero in at least 3 of the 4 calendar years 2021 to 2024.

**It never raises on the data**, for the same reason as H-003. `svetrix-lab preflight` checks the parameters and the snapshot first.

## Experiment `overnight_intraday_butterfly` (H-002)
A short at-the-money iron butterfly (100-point wings) held overnight or intraday on NIFTY weekly options, net of an assumed spread and every statutory charge. Configs: `experiments/E-002-a.yaml` (arm O, overnight) and `E-002-b.yaml` (arm D, intraday). Each run is one trial, so H-002 has exactly 2 trials if each config runs once.

| Param | Meaning |
|---|---|
| `arm` | `O` or `D` |
| `n_boot` | Bootstrap resamples, default 2000 |

Fixed in code, as registered: entry sessions are the first four recorded sessions before each Thursday expiry (the expiry day is never one; an expiry with no own-day file is a counted skip). Arm O decides at the close of the 15:20 IST bar, fills at 15:21 and exits at the open of the 09:21 bar of the next recorded session. Arm D decides at 09:20, fills at 09:21 and exits at the open of the 15:21 bar the same session. Eight fills per trade, each with the assumed half-spread and the dated cost on the date of that order. A trade with any missing or non-positive fill price is a counted skip. Around a holiday two expiries' windows can list the same session; that day is traded once, on the nearest expiry, and the other is a counted skip `day_taken_by_nearer_expiry`. Universe, windows, gate and the Tuesday-regime and validate reporting are as for H-007; the bootstrap block is 20 trades and the minimum develop sample 600.

**Reported, not gated:** gross mean per arm, the weekday-night and long-night (three or more calendar days to the exit, which covers the Friday-to-Monday night and holiday weekends) means, and the paired gross overnight-minus-intraday mean with a block bootstrap interval. The paired figure reads both arms' trades in each run and adds no trial.

**Passes only if all three hold:** the evaluation harness passes on develop, the bootstrap interval for the mean has its lower end above zero, and the mean at the assumed spread is above zero in at least 3 of the 4 years 2021 to 2024.

**It never raises on the data.** `svetrix-lab preflight` checks the parameters, the snapshot, that the cost model has a rate for every session date in the snapshot, and builds the arm's trade records and runs the harness's own record check (no result is computed).

## Experiment `factor_rotation` (H-011)
Each month-end, hold the best of four NSE factor total-return indices (momentum, low volatility, quality, alpha 50) by the L-1 month return, or a cash proxy when all four are negative, and compare the net result with buy-and-hold of the Nifty 50 total return. Reads the index store (`data_snapshot: ~/svetrix-data/store/index_daily`). Configs `E-011-a` to `E-011-d` are lookbacks 3, 6, 9 and 12; 6 is the primary rule, and each config is one trial, so H-011 has exactly 4 trials if each runs once.

| Param | Meaning |
|---|---|
| `lookback` | 3, 6, 9 or 12 months |
| `cash_annual_percent` | Assumed annual return of the cash (arbitrage-fund) proxy, default 6.0 |

**Fixed in code:** the four indices and the benchmark; the ADR-010 windows (rows after 2025-12-31 are dropped at load; data before 2021 only gives signals); the decision uses the month-end close and the position changes at the close of the next trading day (the store has closes only, so the registered next-day open is approximated by the next close); every leg pays 0.10% delivery STT and 5 basis points of slippage, a buy also 0.015% stamp duty, each order Rs 20 brokerage with 18% GST on a Rs 1,00,000 account, and a held factor index pays a 0.30% annual drag (the benchmark 0.10%). These costs are **assumed**, not from the verified cost table, and are labelled.

**Passes only if all hold:** develop Sharpe above the benchmark's, validation Sharpe above the benchmark's, develop maximum drawdown at most 25%, develop annual return above the cash proxy, the develop Sharpe still above the benchmark's when decisions are one trading day later and when slippage is 20% higher, and the deflated Sharpe ratio at the honest trial count of 4 at least 0.95. The metrics also list PSR, the other lookbacks' Sharpe ratios (used only for the DSR variance, no extra trial), switches and days in each holding.

## Experiment `technical_rules` (H-004)
Three fixed technical rules on NIFTY 50 daily bars, long or cash, against buy-and-hold of the Nifty 50 total return. Reads the index store (`data_snapshot: ~/svetrix-data/store/index_daily`). Configs `E-004-a` (T), `E-004-b` (B) and `E-004-c` (M); each is one trial, so H-004 has exactly 3.

| Param | Meaning |
|---|---|
| `rule` | `T` (close above its 200-day average), `B` (long after a close above the previous 20-day high, flat after a close below the previous 10-day low) or `M` (252-day return above zero) |

**Fixed in code, as registered:** signals use only the price series up to the decision close; the position is set at the close of the next trading day and earns the total-return series after it; a purchase pays STT 0.10%, stamp 0.015%, 5 basis points and Rs 20 brokerage with GST on a Rs 1,00,000 account, a sale the same without stamp; a held position pays 0.10% a year and a flat period earns 6.0% a year; the benchmark pays the drag and one purchase. Costs and the cash rate are **assumed**. ADR-010 windows; rows after 2025-12-31 are dropped at load.

**Passes only if all hold:** develop and validate Sharpe above the benchmark's, develop maximum drawdown at most 25%, develop annual return above the cash rate, the develop Sharpe still above the benchmark's with the signal acted on one day later and with 20% higher slippage, and the deflated Sharpe ratio at 3 trials at least 0.95. The deflated ratio and PSR are measured against zero, so they can pass while the rule is still behind the benchmark.

## Experiment `static_mix` (H-020)
A monthly-rebalanced mix of the Nifty 50 total return and GOLDBEES against buy-and-hold of the Nifty. Configs `E-020-a` (arm S, always 50/50) and `E-020-b` (arm F, each half only while that asset is above its 200-day average, otherwise cash). Each is one trial, so H-020 has exactly 2.

| Param | Meaning |
|---|---|
| `arm` | `S` or `F` |

Build the inputs first with `svetrix-lab prepare-mix-snapshot --gold <folder of hand-downloaded GOLDBEES CSVs> --index-store <index_daily> --out <new folder>`. Only files ending on or before 2025 are opened. The 100-for-1 unit split of 2019-12-19 is adjusted, and a one-day move above 15% in either series stops the build.

**Fixed in code, as registered:** targets are decided at each month-end close and traded at the next day's close; weights drift between rebalances; each order pays 0.10% STT and 5 basis points of slippage, a buy 0.015% stamp duty, plus Rs 20 brokerage with GST on a Rs 1,00,000 account; the Nifty holding pays 0.10% a year; cash earns 6.0%; the benchmark pays the drag and one purchase. For arm F the Nifty's average is taken on the total-return level. Costs and cash are **assumed**.

**Passes only if all hold:** develop and validate Sharpe above the benchmark's, develop drawdown no worse than the benchmark's, develop annual return above cash, the develop Sharpe still above with rebalances one day later and with 20% more slippage, and the deflated Sharpe ratio at 2 trials at least 0.95 (measured against zero). Gold was chosen knowing it rose in 2024 and 2025, so a pass is weak evidence.

### Inputs
Build the snapshot with `svetrix-lab prepare-weekly-snapshot` **without** `--expiry-day-only`, because this test reads every session of each expiry window. The 2025-12-31 cut-off and the hold-out guard are unchanged.

### Inputs
`svetrix-lab prepare-weekly-snapshot --expiry-day-only ...` builds the snapshot with only each expiry's own-day candle file (about one file per week instead of five). The cut-off of 2025-12-31 and the hold-out guard are the same as for H-003.

### Inputs
`svetrix-lab build-spread-table <depth_dir> --out <file>` builds the half-spread by option price band from recorded order-book depth (best bid and ask, sane books only). A band with fewer than 30 snapshots borrows the nearest populated one, the wider on a tie. `svetrix-lab prepare-weekly-snapshot` copies the candles, the NIFTY 50 closes and the spread table into one folder the manifest can hash. **It leaves out every row after 2025-12-31**, so the 2026 hold-out cannot reach the experiment. Build both outside every repository.


## Experiment `stock_momentum` (H-021)
Twice-yearly momentum on the 200 most traded NSE company shares as they stood on each rebalance date. Config `E-021.yaml`; the rule has no parameters and H-021 has exactly 1 trial.

Inputs, in order:
1. NSE files downloaded **by hand**: the equity bhavcopy of each rebalance date, `symbolchange.csv`, and the corporate actions CSV.
2. `svetrix-lab fetch-stock-prices --raw <folder> --out <prices>`: daily closes 2020 to 2025 from the Groww API, read only, one file per symbol, resumable, about five hours. No 2026 date is requested.
3. `svetrix-lab prepare-stock-snapshot --raw ... --prices ... --index-store ... --actions ... --out <new folder>`: joins renames, applies splits and bonuses only where the raw prices show them, and lists in `flags.json` every action applied or not seen, every unexplained move beyond 40% and every company with no prices. Read that file before a run.

**Not adjusted:** rights issues, demergers and dividends. The strategy and the equal-weight comparator are price only; the Nifty comparator includes dividends.

`svetrix-lab preflight` checks structure only: the rebalance dates and that 200 names are eligible on each. It computes no ranking or value.

## Experiment `low_volatility` (H-022)
The 15 least volatile names of the same 200, twice a year. Config `E-022.yaml`; no parameters, exactly 1 trial. It reads the same snapshot as `stock_momentum` and uses the same universe, execution, costs and comparators. Volatility is over the last 251 sessions. Gate Sharpe ratios are in excess of a 6% cash rate; the zero-rate ones are also reported. Preflight checks structure only.

## PT-001 paper ledger (`paper-mix`)
Not an experiment and not a trial: a forward paper record of the plan `PT-001` in the documentation vault. No order is ever placed.

```
svetrix-lab paper-mix init --start YYYY-MM-DD   # once; the ledger is never overwritten
svetrix-lab paper-mix update                    # records every complete day not yet recorded
svetrix-lab paper-mix status
```

`update --telegram <folder>` also sends the days not yet reported, and any failure, to one Telegram chat; `test-message --telegram <folder>` checks the setup. The folder holds `telegram-bot-token` and `telegram-chat-id`, written by hand and kept outside every repository. Nothing is read from Telegram. `ops/` has the systemd units that run this daily; keep exactly one machine writing the ledger.

The ledger (default `~/svetrix-data/paper/pt-001.jsonl`) is hash-chained and append-only, and `update` catches up on missed days, so it can be run whenever convenient. Closes come from the Groww API, read only; a day counts as complete after 18:00 IST. `update` stops and records nothing if only one of the two closes exists or a price moves more than 15% in a day (a unit split needs a human decision). The charge rates in the code are **unverified** secondary figures, and each entry says so.

## EL-001 event log (`event`)
Not an experiment. A forward, append-only record of events for tests that come later. Entries are typed by hand; the tool sets the time and chains the hashes. No price or outcome is stored.

```
svetrix-lab event add --symbol INFY --kind results --source "<link>" --note "profit above last year" --score 1
svetrix-lab event list
```

`kind` is `results`, `insider`, `news` or `other`. `score` is -2 (clearly bad) to 2 (clearly good), judged when seen. The default log is `~/svetrix-data/paper/events.jsonl`.
