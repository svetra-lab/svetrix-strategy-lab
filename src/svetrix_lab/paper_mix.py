"""PT-001: forward paper trade of a 50/50 Nifty ETF and gold ETF mix. Paper only, no orders.

The rules are those of ``12-paper-trading/PT-001-nifty-gold-mix.md`` in the documentation vault,
approved before the first record:

* Rs 1,00,000 split 50/50 between NIFTYBEES and GOLDBEES, whole units, the rest in cash at 0%.
* The first decision is the close of the first recorded day, filled at the next recorded close.
  After that the decision is the last trading day of each month and the fill is the first trading
  day of the next, which is recognised from the dates themselves (no holiday list is needed).
* A buy fills at the close plus 5 basis points and a sale at the close minus 5.
* Drawdown stop: a value 25% or more below the highest value so far sells everything at the next
  close and no further trade is made.
* Benchmark: NIFTYBEES bought once at the first fill and held.
* Taxes are not modelled (owner's choice).

The ledger is a hash-chained JSON-lines file outside every repository. Entries are only appended.
Everything shown is replayed from the recorded prices, so the same prices give the same ledger.
Only daily closes are read, from the day the paper trade starts. The Groww API sometimes omits a
candle's open, which is why nothing else is used.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

from svetrix_core.common.errors import SvetrixError

from svetrix_lab.weekly_snapshot import _outside_git

IST = timezone(timedelta(hours=5, minutes=30))
SYMBOLS = ("NIFTYBEES", "GOLDBEES")
BENCHMARK = "NIFTYBEES"
CAPITAL = 100_000.0
TARGET = 0.5
SLIPPAGE = 0.0005
STOP_DRAWDOWN = 0.25
MAX_DAILY_MOVE = 0.15  # a larger move is treated as a data problem (a unit split, say)
DAY_COMPLETE_AT = time(18, 0)  # IST: before this, today's daily candle may be partial

# Charges. Read from secondary sources (broker pages and summaries), not verified against the
# exchange circulars or a contract note. Each ledger entry carries this note.
RATES_NOTE = "unverified secondary rates, 2026-12-05"
BROKERAGE_CAP = 20.0
BROKERAGE_RATE = 0.001
BROKERAGE_MIN = 5.0
EXCHANGE_RATE = 0.0000307
SEBI_RATE = 0.000001  # Rs 10 per crore
GST = 0.18
STAMP_BUY = 0.00015
STT_SELL = {"NIFTYBEES": 0.00001, "GOLDBEES": 0.0}
DEPOSITORY_PER_SALE = 20.0


class PaperError(SvetrixError):
    """The paper ledger or its inputs are invalid."""


def charges(symbol: str, side: str, value: float) -> dict[str, float]:
    """Every charge on one order of ``value`` rupees, itemised."""
    brokerage = max(BROKERAGE_MIN, min(BROKERAGE_CAP, value * BROKERAGE_RATE))
    exchange = value * EXCHANGE_RATE
    sebi = value * SEBI_RATE
    depository = DEPOSITORY_PER_SALE if side == "sell" else 0.0
    out = {
        "brokerage": brokerage,
        "exchange": exchange,
        "sebi": sebi,
        "depository": depository,
        "gst": GST * (brokerage + exchange + sebi + depository),
        "stamp": value * STAMP_BUY if side == "buy" else 0.0,
        "stt": value * STT_SELL[symbol] if side == "sell" else 0.0,
    }
    out = {k: round(v, 2) for k, v in out.items()}
    out["total"] = round(sum(out.values()), 2)
    return out


@dataclass
class Book:
    """Units and cash of one portfolio."""

    cash: float = CAPITAL
    units: dict[str, int] = field(default_factory=lambda: {s: 0 for s in SYMBOLS})

    def value(self, closes: dict[str, float]) -> float:
        return self.cash + sum(self.units[s] * closes[s] for s in SYMBOLS)

    def order(self, symbol: str, side: str, units: int, close: float) -> dict[str, Any]:
        price = round(close * (1 + SLIPPAGE if side == "buy" else 1 - SLIPPAGE), 4)
        value = units * price
        fee = charges(symbol, side, value)
        if side == "buy":
            self.cash -= value + fee["total"]
            self.units[symbol] += units
        else:
            self.cash += value - fee["total"]
            self.units[symbol] -= units
        return {
            "symbol": symbol,
            "side": side,
            "units": units,
            "close": close,
            "price": price,
            "value": round(value, 2),
            "charges": fee,
        }

    def affordable(self, symbol: str, wanted: int, close: float) -> int:
        """The most of ``wanted`` units that cash covers, charges included."""
        price = close * (1 + SLIPPAGE)
        units = max(wanted, 0)
        while (
            units > 0 and units * price + charges(symbol, "buy", units * price)["total"] > self.cash
        ):
            units -= 1
        return units

    def rebalance(
        self, targets: dict[str, float], closes: dict[str, float]
    ) -> list[dict[str, Any]]:
        total = self.value(closes)
        wanted = {s: math.floor(targets[s] * total / closes[s]) for s in SYMBOLS}
        orders = []
        for s in SYMBOLS:
            if wanted[s] < self.units[s]:
                orders.append(self.order(s, "sell", self.units[s] - wanted[s], closes[s]))
        for s in SYMBOLS:
            units = self.affordable(s, wanted[s] - self.units[s], closes[s])
            if units > 0:
                orders.append(self.order(s, "buy", units, closes[s]))
        return orders


def replay(prices: list[tuple[date, dict[str, float]]]) -> list[dict[str, Any]]:
    """One entry per recorded day: fills made at that close, values and any stop."""
    book, bench = Book(), Book()
    peak = CAPITAL
    stopped = False
    pending: str | None = None  # "stop" after the drawdown limit is crossed
    out: list[dict[str, Any]] = []
    for i, (day, closes) in enumerate(prices):
        orders: list[dict[str, Any]] = []
        reason = None
        if i > 0:
            previous = prices[i - 1][0]
            if i == 1:
                orders = book.rebalance({s: TARGET for s in SYMBOLS}, closes)
                reason = "initial"
                bench_units = bench.affordable(
                    BENCHMARK, math.floor(CAPITAL / closes[BENCHMARK]), closes[BENCHMARK]
                )
                bench.order(BENCHMARK, "buy", bench_units, closes[BENCHMARK])
            elif pending == "stop":
                orders = book.rebalance({s: 0.0 for s in SYMBOLS}, closes)
                reason, pending, stopped = "drawdown stop", None, True
            elif not stopped and (day.year, day.month) != (previous.year, previous.month):
                orders = book.rebalance({s: TARGET for s in SYMBOLS}, closes)
                reason = "monthly"
        value = book.value(closes)
        peak = max(peak, value)
        drawdown = 1 - value / peak
        if i > 0 and not stopped and pending is None and drawdown >= STOP_DRAWDOWN:
            pending = "stop"
        out.append(
            {
                "date": day.isoformat(),
                "closes": closes,
                "reason": reason,
                "orders": orders,
                "units": dict(book.units),
                "cash": round(book.cash, 2),
                "value": round(value, 2),
                "benchmark_value": round(bench.value(closes) if i > 0 else CAPITAL, 2),
                "peak": round(peak, 2),
                "drawdown_percent": round(100 * drawdown, 2),
                "stop_triggered": pending == "stop",
                "stopped": stopped,
                "rates": RATES_NOTE,
            }
        )
    return out


def _digest(previous: str, entry: dict[str, Any]) -> str:
    body = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((previous + body).encode("utf-8")).hexdigest()


def read_ledger(path: Path) -> tuple[date, list[dict[str, Any]]]:
    """The start date and the day entries, after checking the hash chain."""
    if not path.is_file():
        raise PaperError(f"no ledger at {path}; run init first")
    previous, entries = "", []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
            digest = record.pop("hash")
        except (ValueError, KeyError, AttributeError) as exc:
            raise PaperError(f"ledger line {number} is unreadable") from exc
        if digest != _digest(previous, record):
            raise PaperError(f"ledger line {number} does not match its hash: it was changed")
        previous = digest
        entries.append(record)
    if not entries or entries[0].get("kind") != "start":
        raise PaperError("the ledger has no start entry")
    return date.fromisoformat(entries[0]["start"]), entries[1:]


def _append(path: Path, previous: str, entry: dict[str, Any]) -> str:
    digest = _digest(previous, entry)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**entry, "hash": digest}, sort_keys=True) + "\n")
    return digest


def init(path: str | Path, start: date) -> None:
    target = Path(path).expanduser()
    _outside_git(target.parent)
    if target.exists():
        raise PaperError(f"{target} already exists; a ledger is never overwritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    _append(
        target,
        "",
        {"kind": "start", "plan": "PT-001", "start": start.isoformat(), "capital": CAPITAL},
    )


def last_complete_day(now: datetime) -> date:
    local = now.astimezone(IST)
    return local.date() if local.time() >= DAY_COMPLETE_AT else local.date() - timedelta(days=1)


Fetch = Callable[[str, date, date], dict[date, float]]


def groww_fetch() -> Fetch:
    """Daily closes from the Groww API, read only."""
    from svetrix_core.marketdata.groww.client import GrowwClient
    from svetrix_core.marketdata.groww.credentials import load_credentials

    client = GrowwClient(load_credentials())

    def fetch(symbol: str, first: date, last: date) -> dict[date, float]:
        out: dict[date, float] = {}
        cursor = first
        while cursor <= last:
            end = min(cursor + timedelta(days=149), last)
            payload = client.get(
                "/historical/candles",
                {
                    "exchange": "NSE",
                    "segment": "CASH",
                    "groww_symbol": f"NSE-{symbol}",
                    "start_time": f"{cursor.isoformat()} 00:00:00",
                    "end_time": f"{end.isoformat()} 23:59:59",
                    "candle_interval": "1day",
                },
            )
            try:
                for row in payload["candles"]:
                    day = date.fromisoformat(str(row[0])[:10])
                    if row[4] is not None and first <= day <= last:
                        out[day] = float(row[4])
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise PaperError(f"unexpected candle reply for {symbol}") from exc
            cursor = end + timedelta(days=1)
        return out

    return fetch


def update(path: str | Path, fetch: Fetch, now: datetime) -> list[dict[str, Any]]:
    """Append every complete day that is not yet recorded. Returns the new entries."""
    target = Path(path).expanduser()
    start, entries = read_ledger(target)
    last = last_complete_day(now)
    have = [(date.fromisoformat(e["date"]), e["closes"]) for e in entries]
    first = have[-1][0] + timedelta(days=1) if have else start
    if first > last:
        return []
    series = {s: fetch(s, first, last) for s in SYMBOLS}
    days = sorted(set(series[SYMBOLS[0]]) & set(series[SYMBOLS[1]]))
    only_one = sorted(set(series[SYMBOLS[0]]) ^ set(series[SYMBOLS[1]]))
    if only_one and (not days or only_one[0] < days[-1]):
        raise PaperError(f"only one of the two closes exists for {only_one[0]}; nothing recorded")
    new = [(d, {s: series[s][d] for s in SYMBOLS}) for d in days]
    chain = have + new
    for (_, before), (day, after) in zip(chain, chain[1:], strict=False):
        for s in SYMBOLS:
            if not after[s] > 0 or abs(after[s] / before[s] - 1) > MAX_DAILY_MOVE:
                raise PaperError(f"{s} moved more than 15% into {day}: check for a split")
    replayed = replay(chain)
    if replayed[: len(entries)] != [{k: v for k, v in e.items() if k != "kind"} for e in entries]:
        raise PaperError("the recorded days do not replay to the same values; rules changed?")
    previous = json.loads(target.read_text(encoding="utf-8").splitlines()[-1])["hash"]
    added = replayed[len(entries) :]
    for entry in added:
        previous = _append(target, previous, {"kind": "day", **entry})
    return added


def summary(path: str | Path) -> list[str]:
    start, entries = read_ledger(Path(path).expanduser())
    if not entries:
        return [f"PT-001 starts on {start}: no day recorded yet"]
    last = entries[-1]
    worst = max(e["drawdown_percent"] for e in entries)
    lines = [
        f"PT-001 since {entries[0]['date']}, {len(entries)} day(s), last {last['date']}",
        f"value Rs {last['value']:,.2f}  benchmark Rs {last['benchmark_value']:,.2f}",
        f"units {last['units']}  cash Rs {last['cash']:,.2f}",
        f"drawdown {last['drawdown_percent']}% now, {worst}% worst (stop at 25%)",
        f"fills on {sum(1 for e in entries if e['orders'])} day(s), charges Rs "
        f"{sum(o['charges']['total'] for e in entries for o in e['orders']):,.2f}",
    ]
    if last["stop_triggered"]:
        lines.append("STOP TRIGGERED: everything is sold at the next close")
    if last["stopped"]:
        lines.append("STOPPED: review before anything else")
    return lines


def _sent_marker(path: Path) -> Path:
    return path.with_name(path.name + ".sent")


def unsent(path: str | Path) -> list[dict[str, Any]]:
    """Recorded days that no message has reported yet."""
    target = Path(path).expanduser()
    _, entries = read_ledger(target)
    marker = _sent_marker(target)
    last = marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""
    return [e for e in entries if e["date"] > last]


def mark_sent(path: str | Path, day: str) -> None:
    _sent_marker(Path(path).expanduser()).write_text(day + "\n", encoding="utf-8")


def message(entries: list[dict[str, Any]]) -> str:
    """What to report about ``entries``, oldest first. Paper figures only."""
    last = entries[-1]
    lines = ["PT-001 PAPER record (no real order, nothing to do unless it says STOP)"]
    for entry in entries:
        for order in entry["orders"]:
            lines.append(
                f"{entry['date']} {entry['reason']}: paper {order['side']} {order['units']} "
                f"{order['symbol']} at {order['price']}"
            )
    lines.append(f"{len(entries)} new day(s), to {last['date']}")
    lines.append(f"Value Rs {last['value']:,.2f}, benchmark Rs {last['benchmark_value']:,.2f}")
    lines.append(f"Fall from peak {last['drawdown_percent']}% (stop at 25%)")
    if last["stop_triggered"]:
        lines.append("STOP TRIGGERED: the paper holdings are sold at the next close")
    if last["stopped"]:
        lines.append("STOPPED: review before anything else")
    return "\n".join(lines)
