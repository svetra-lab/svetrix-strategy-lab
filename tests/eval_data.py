"""Synthetic trade records for the evaluation tests. No real or recorded data."""

from datetime import date, timedelta


def fill(value=1_000_000, spread=100, side="sell"):
    return {"side": side, "value_paise": value, "half_spread_paise": spread}


def record(day, gross, *, strategy=True, rule=False, fills=None):
    return {
        "day": day.isoformat(),
        "gross_pnl_paise": gross,
        "fills": fills if fills is not None else [fill(), fill(side="buy")],
        "strategy": strategy,
        "rule": rule,
    }


def weekdays(n, start=date(2026, 1, 5)):
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def edge_spec(*, take_winners=True, n=60, **extra):
    """Every third day wins 3000 paise gross and the rest lose 500. The strategy takes the winners
    (or, when take_winners is false, the losers)."""
    records = []
    for i, d in enumerate(weekdays(n)):
        win = i % 3 == 0
        records.append(record(d, 3000 if win else -500, strategy=(win == take_winners)))
    return {"experiment": "synthetic", "seed": 7, "records": records, **extra}
