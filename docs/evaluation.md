# Evaluation harness

`svetrix-lab evaluate <input.json> [--out report.json]` judges a set of trade records with a cost sweep, baseline controls and metric checks. It works on records from any backtester. It reads a file, writes at most one report, places no order and uses no network. Exit code 0 is a pass, 1 a fail, 2 a malformed input.

It exists because published backtests keep failing the same ways: a positive result that flips sign when nominal slippage is replaced by the real half-spread, a filter credited for luck, costs applied to one arm only, Sharpe annualised with the wrong factor. The pass rule is fixed in code and printed in every report, so it is written before any result.

## Input
One JSON object. Money is **integer paise**. Keys are closed: an unknown key is refused.

| Key | Meaning |
|---|---|
| `experiment` | Name for the report |
| `seed` | Integer. The report is identical for the same input and seed |
| `records` | One record per candidate entry day (see below). Days must be unique |
| `alpha` | Random-entry threshold, default 0.05 |
| `n_draws`, `n_boot`, `block` | Random draws (2000), bootstrap resamples (2000), bootstrap block length in days (5) |
| `flat_bps` | Flat cost levels, default `[0, 10, 20, 50]` |
| `stress_percent` | Spread stress, default 120 (a 20% worse spread) |
| `has_filter` | `true` if the strategy skips candidate days by a filter. Enables the no-op check |
| `reported` | Metrics someone else reported (`mean_paise`, `median_paise`, `hit_rate`, `total_paise`, `max_drawdown_paise`, `periods_per_year`, `sharpe`). Each is recomputed and compared |

A record: `day` (ISO date), `gross_pnl_paise`, `fills` (each `side`, `value_paise`, `half_spread_paise` or null, and an optional `fee_paise`: the statutory charges and brokerage of that order from the cost model, added to the recorded-spread scenarios and ignored by the flat levels), `strategy` (true on days the strategy took), `rule` (true on days a deterministic baseline rule would take). Every record is a candidate entry day, so the controls can ask whether the strategy chose better than chance. Do not commit real or recorded data. Tests use synthetic records only.

## What it computes
1. **Cost sweep.** Net result of the strategy's trades at flat 0, 10, 20 and 50 bps of premium per fill, at the recorded half-spread, and at the spread stressed by `stress_percent`. A scenario that needs spreads is **unavailable** if any taken fill has none, and an unavailable scenario never passes. The statutory and brokerage model (ADR-012) plugs in as the `base` cost function of the spread scenario once it exists.
2. **Controls**, all on net results at the recorded spread. Stay flat. Always enter every candidate day. A random-entry permutation control: draw as many random days as the strategy took, 2000 times, and report the share at least as good (with a +1 correction). A paired circular block bootstrap interval of strategy minus each baseline, which keeps day-to-day dependence. A strategy that took every day made no choice, so random entry does not apply.
3. **Metric recomputation and vetoes.** Mean, median, hit rate, total, maximum drawdown and Sharpe, with observations per year taken from the real date spacing, not a fixed 252. Vetoes: costs not applied (net equals gross although fills exist), and a filter that takes every candidate day or none.

## Pass rule
All of these must hold, and every failure is listed in the report:
- At the recorded spread **and** at the stressed spread, mean and median net result are above zero.
- When days were chosen, the random-entry p-value is at most `alpha`.
- When a baseline rule is marked, the strategy beats it with a bootstrap interval whose lower end is above zero.
- No veto fails and every reported metric matches its recomputation within 1%.

A pass means the strategy survived these tests on these records. It is not evidence of an edge until the experiment is also registered, run on the validation and hold-out windows (ADR-010), and counted in the trial registry.

## Not yet covered
Planted-leak tests (need the Phase 3 backtester), the real ADR-012 cost model and recorded spread table, and a cross-check of the cost table against LEAN's India fee models. Tracked in the ticket.
