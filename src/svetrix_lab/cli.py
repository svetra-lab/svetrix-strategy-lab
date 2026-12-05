"""Command line: register hypotheses, run experiments, reproduce runs, list trials."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, date, datetime
from pathlib import Path

from svetrix_core.common.errors import SvetrixError

from svetrix_lab import (
    event_log,
    mix_snapshot,
    paper_mix,
    spreads,
    stock_data,
    stock_snapshot,
    telegram,
    weekly_snapshot,
)
from svetrix_lab.evaluation.evaluate import evaluate_file
from svetrix_lab.experiments import PREFLIGHTS
from svetrix_lab.formats import load_experiment_config, load_hypothesis
from svetrix_lab.registry import Registry
from svetrix_lab.runner import reproduce, resolve_snapshot, run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="svetrix-lab", description=__doc__)
    parser.add_argument("--registry", default="registry.sqlite", help="registry database path")
    parser.add_argument("--runs-dir", default="runs", help="where run folders are written")
    parser.add_argument("--repo", default=".", help="repository root recorded in manifests")
    sub = parser.add_subparsers(dest="command", required=True)

    hyp = sub.add_parser("hypothesis", help="hypothesis commands")
    hyp_sub = hyp.add_subparsers(dest="action", required=True)
    reg = hyp_sub.add_parser("register", help="pre-register a hypothesis file")
    reg.add_argument("file")

    run = sub.add_parser("run", help="run an experiment config")
    run.add_argument("config")

    pre = sub.add_parser(
        "preflight", help="check a config and its snapshot without counting a trial"
    )
    pre.add_argument("config")

    rep = sub.add_parser("reproduce", help="re-run a recorded run and compare")
    rep.add_argument("run_dir")
    rep.add_argument("--snapshot", help="use this data folder instead of the recorded one")

    ev = sub.add_parser("evaluate", help="cost sweep, controls and checks on a trade-record file")
    ev.add_argument("input", help="JSON file of records (see docs/evaluation.md)")
    ev.add_argument("--out", help="write the full report here as JSON")

    sp = sub.add_parser("build-spread-table", help="measured half-spread by price band from depth")
    sp.add_argument("depth_dir", help="recorded depth folder holding trade_date=* subfolders")
    sp.add_argument("--out", required=True, help="where to write the table (outside every repo)")

    snap = sub.add_parser("prepare-weekly-snapshot", help="inputs for H-003, without 2026 data")
    snap.add_argument("--recorded", required=True, help="recorded data folder (has candles/)")
    snap.add_argument("--index-store", required=True, help="index_daily folder from svetrix-data")
    snap.add_argument("--spread-table", required=True, help="table from build-spread-table")
    snap.add_argument("--out", required=True, help="new empty folder outside every repo")
    snap.add_argument(
        "--expiry-day-only",
        action="store_true",
        help="copy only each expiry's own-day candle file (inputs for H-007)",
    )

    mix = sub.add_parser("prepare-mix-snapshot", help="inputs for H-020, without 2026 data")
    mix.add_argument("--gold", required=True, help="folder of hand-downloaded GOLDBEES CSV files")
    mix.add_argument("--index-store", required=True, help="index_daily folder from svetrix-data")
    mix.add_argument("--out", required=True, help="new empty folder outside every repo")

    paper = sub.add_parser("paper-mix", help="PT-001 paper ledger (no orders are placed)")
    paper.add_argument("action", choices=("init", "update", "status", "test-message"))
    paper.add_argument("--ledger", default="~/svetrix-data/paper/pt-001.jsonl")
    paper.add_argument("--start", help="init only: first day to record, YYYY-MM-DD")
    paper.add_argument(
        "--telegram", help="folder holding the bot token and chat id; report new days and failures"
    )

    event = sub.add_parser("event", help="EL-001 event log: add an entry or list the log")
    event.add_argument("action", choices=("add", "list"))
    event.add_argument("--log", default="~/svetrix-data/paper/events.jsonl")
    event.add_argument("--symbol", help="NSE symbol, for example RELIANCE")
    event.add_argument("--kind", choices=event_log.KINDS)
    event.add_argument("--source", help="where you saw it: a link or a name")
    event.add_argument("--note", help="one line on what happened")
    event.add_argument("--score", type=int, choices=event_log.SCORES, help="-2 bad to 2 good")
    event.add_argument("--scorer", default="owner", help="who scored it, or a model version")

    fetch = sub.add_parser("fetch-stock-prices", help="Groww daily closes 2020 to 2025 (H-021)")
    fetch.add_argument("--raw", required=True, help="folder with the hand-downloaded NSE files")
    fetch.add_argument("--out", required=True, help="folder for one price file per symbol")

    stocks = sub.add_parser("prepare-stock-snapshot", help="inputs for H-021")
    stocks.add_argument("--raw", required=True)
    stocks.add_argument("--prices", required=True)
    stocks.add_argument("--index-store", required=True)
    stocks.add_argument("--actions", required=True, help="NSE corporate actions CSV")
    stocks.add_argument("--out", required=True, help="new empty folder outside every repo")

    trials = sub.add_parser("trials", help="list every trial for a hypothesis")
    trials.add_argument("hypothesis_id")
    return parser


def _paper_update(ledger: str, folder: str | None) -> list[dict]:
    """Update the ledger. With ``folder``, report unsent days, or the failure, to Telegram."""
    config = telegram.load_config(folder) if folder else None
    try:
        added = paper_mix.update(ledger, paper_mix.groww_fetch(), datetime.now(UTC))
    except Exception as exc:
        if config:
            # only our own messages are safe to repeat; others are named by type
            detail = str(exc) if isinstance(exc, paper_mix.PaperError) else type(exc).__name__
            telegram.send(config, f"PT-001 update FAILED, nothing new recorded: {detail}")
        raise
    if config:
        pending = paper_mix.unsent(ledger)
        if pending:
            telegram.send(config, paper_mix.message(pending))
            paper_mix.mark_sent(ledger, pending[-1]["date"])
    return added


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        registry = Registry(args.registry)
        if args.command == "hypothesis":
            hypothesis = load_hypothesis(args.file)
            created = registry.register_hypothesis(hypothesis)
            print(f"{'registered' if created else 'already registered'} {hypothesis.id}")
        elif args.command == "run":
            manifest = run_experiment(
                args.config,
                registry=registry,
                runs_dir=Path(args.runs_dir),
                repo_root=Path(args.repo),
            )
            print(
                f"run {manifest.run_id} trial {manifest.trial_counter} "
                f"result {manifest.result_hash} dirty={manifest.dirty}"
            )
        elif args.command == "preflight":
            cfg = load_experiment_config(args.config)
            check = PREFLIGHTS.get(cfg.experiment)
            if check is None:
                print(f"no preflight for {cfg.experiment}; nothing checked")
                return 0
            problems = check(
                dict(cfg.params), cfg.seed, resolve_snapshot(Path(args.config), cfg.data_snapshot)
            )
            for problem in problems:
                print(f"  problem: {problem}")
            print(
                "PREFLIGHT OK" if not problems else f"PREFLIGHT FAILED: {len(problems)} problem(s)"
            )
            return 1 if problems else 0
        elif args.command == "reproduce":
            report = reproduce(args.run_dir, snapshot_override=args.snapshot)
            print(("REPRODUCED: " if report.ok else "NOT REPRODUCED: ") + report.detail)
            for name, passed in report.checks.items():
                print(f"  {name}: {'ok' if passed else 'FAILED'}")
            return 0 if report.ok else 1
        elif args.command == "evaluate":
            report = evaluate_file(args.input, args.out)
            print(("PASSED: " if report["passed"] else "FAILED: ") + report["experiment"])
            for row in report["sweep"]:
                if row["available"]:
                    mean, median = row["mean_paise"], row["median_paise"]
                    print(f"  {row['name']}: mean {mean:.0f} median {median:.0f} paise")
                else:
                    print(f"  {row['name']}: unavailable")
            for reason in report["failures"]:
                print(f"  fail: {reason}")
            return 0 if report["passed"] else 1
        elif args.command == "build-spread-table":
            pairs, sessions = spreads.quotes_from_depth(args.depth_dir)
            table = spreads.build_table(pairs, sessions)
            out = Path(args.out).expanduser()
            weekly_snapshot._outside_git(out.parent)
            spreads.write_table(table, out)
            print(
                f"{table['n_quotes']} quotes from {len(sessions)} session(s): {', '.join(sessions)}"
            )
            for band in table["bands"]:
                hi = "up" if band["high"] is None else band["high"]
                med = band["median_half_spread"]
                flag = "" if band["n"] >= table["min_obs"] else "  (too thin, borrows a neighbour)"
                head = f"  {band['low']:>6} to {hi!s:>5}: n={band['n']:>5}"
                print(f"{head} median half-spread {med}{flag}")
        elif args.command == "prepare-weekly-snapshot":
            report = weekly_snapshot.prepare(
                args.recorded,
                args.index_store,
                args.spread_table,
                args.out,
                expiry_day_only=args.expiry_day_only,
            )
            for key, value in report.items():
                print(f"  {key}: {value}")
        elif args.command == "prepare-mix-snapshot":
            report = mix_snapshot.prepare(args.gold, args.index_store, args.out)
            for key, value in report.items():
                print(f"  {key}: {value}")
        elif args.command == "paper-mix":
            if args.action == "test-message":
                if not args.telegram:
                    raise paper_mix.PaperError("test-message needs --telegram")
                telegram.send(telegram.load_config(args.telegram), "PT-001 test message (paper)")
                print("sent")
                return 0
            if args.action == "init":
                if not args.start:
                    raise paper_mix.PaperError("init needs --start YYYY-MM-DD")
                paper_mix.init(args.ledger, date.fromisoformat(args.start))
            elif args.action == "update":
                added = _paper_update(args.ledger, args.telegram)
                print(f"recorded {len(added)} new day(s)")
                for entry in added:
                    for order in entry["orders"]:
                        print(
                            f"  {entry['date']} {entry['reason']}: {order['side']} "
                            f"{order['units']} {order['symbol']} at {order['price']}"
                        )
            for line in paper_mix.summary(args.ledger):
                print(line)
        elif args.command == "event":
            if args.action == "add":
                missing = [n for n in ("symbol", "kind", "source", "note") if not getattr(args, n)]
                if missing or args.score is None:
                    raise event_log.EventLogError(
                        "add needs --symbol, --kind, --source, --note and --score"
                    )
                entry = event_log.add(
                    args.log,
                    symbol=args.symbol,
                    kind=args.kind,
                    source=args.source,
                    note=args.note,
                    score=args.score,
                    scorer=args.scorer,
                )
                print(f"recorded #{entry['n']} at {entry['seen_at']}")
            else:
                for line in event_log.summary(args.log):
                    print(line)
        elif args.command == "fetch-stock-prices":
            from svetrix_core.marketdata.groww.client import GrowwClient
            from svetrix_core.marketdata.groww.credentials import load_credentials

            raw = Path(args.raw).expanduser()
            symbols = stock_data.all_symbols(
                stock_data.read_memberships(raw),
                stock_data.read_renames(raw / "symbolchange.csv"),
            )
            client = GrowwClient(load_credentials())
            print(stock_data.fetch_all(client.get, symbols, Path(args.out).expanduser()))
        elif args.command == "prepare-stock-snapshot":
            report = stock_snapshot.prepare(
                args.raw, args.prices, args.index_store, args.actions, args.out
            )
            for key, value in report.items():
                print(f"  {key}: {value}")
        elif args.command == "trials":
            rows = registry.trials(args.hypothesis_id)
            print(f"{args.hypothesis_id}: {len(rows)} trial(s) counted")
            for row in rows:
                print(f"  #{row['trial_number']} {row['run_id']} {row['status']}")
    except SvetrixError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
