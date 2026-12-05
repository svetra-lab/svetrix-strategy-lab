import json
from datetime import UTC, date, datetime, timedelta

import pytest

from svetrix_lab import paper_mix as pm
from svetrix_lab import telegram
from svetrix_lab.cli import main


def day(d, nifty=290.0, gold=100.0):
    return (d, {"NIFTYBEES": nifty, "GOLDBEES": gold})


DEC = [day(date(2026, 12, 29)), day(date(2026, 12, 30)), day(date(2026, 12, 31))]


def test_charges_known_answers():
    buy = pm.charges("GOLDBEES", "buy", 50_000)
    assert (
        buy["brokerage"] == 20.0
        and buy["stamp"] == 7.5
        and buy["depository"] == 0
        and buy["stt"] == 0
    )
    sell = pm.charges("NIFTYBEES", "sell", 3_000)
    assert sell["brokerage"] == 5.0 and sell["depository"] == 20.0 and sell["stt"] == 0.03
    assert sell["gst"] == round(
        0.18 * (5 + 3_000 * pm.EXCHANGE_RATE + 3_000 * pm.SEBI_RATE + 20), 2
    )
    assert sell["total"] == pytest.approx(sum(v for k, v in sell.items() if k != "total"))


def test_the_first_fill_is_the_day_after_the_first_record_and_cash_never_goes_negative():
    out = pm.replay(DEC[:2])
    assert out[0]["orders"] == [] and out[0]["value"] == pm.CAPITAL
    first = out[1]
    assert first["reason"] == "initial" and [o["side"] for o in first["orders"]] == ["buy", "buy"]
    assert first["orders"][0]["price"] == round(290 * 1.0005, 4)
    assert first["cash"] >= 0 and first["units"] == {"NIFTYBEES": 172, "GOLDBEES": 500}
    assert first["value"] < pm.CAPITAL  # slippage and charges


def test_the_monthly_rebalance_happens_on_the_first_recorded_day_of_a_new_month():
    prices = DEC + [day(date(2027, 1, 1), 290, 130), day(date(2027, 1, 4), 290, 130)]
    out = pm.replay(prices)
    assert [e["reason"] for e in out] == [None, "initial", None, "monthly", None]
    sides = {o["symbol"]: o["side"] for o in out[3]["orders"]}
    assert sides == {"GOLDBEES": "sell", "NIFTYBEES": "buy"}
    assert out[3]["cash"] >= 0
    half = out[3]["units"]["GOLDBEES"] * 130 / out[3]["value"]
    assert half == pytest.approx(0.5, abs=0.01)


def test_the_stop_sells_everything_at_the_next_close_and_trading_ends():
    prices = DEC[:2] + [
        day(date(2026, 12, 31), 200, 70),
        day(date(2027, 1, 1), 200, 70),
        day(date(2027, 2, 1), 300, 100),
    ]
    out = pm.replay(prices)
    assert out[2]["stop_triggered"] is True and out[2]["orders"] == []
    assert out[3]["reason"] == "drawdown stop" and out[3]["units"] == {
        "NIFTYBEES": 0,
        "GOLDBEES": 0,
    }
    assert out[4]["orders"] == [] and out[4]["stopped"] is True


def test_the_benchmark_buys_once_and_holds():
    out = pm.replay(DEC[:2] + [day(date(2027, 1, 1), 319, 100)])
    assert out[2]["benchmark_value"] > out[1]["benchmark_value"] * 1.09


def fake(prices):
    asked = []

    def fetch(symbol, first, last):
        asked.append((symbol, first, last))
        return {d: c[symbol] for d, c in prices if first <= d <= last}

    return fetch, asked


def at(d, hour=20):
    return datetime(d.year, d.month, d.day, hour - 5, 0, tzinfo=UTC) - timedelta(minutes=30)


def test_update_appends_catches_up_and_never_asks_before_the_start(tmp_path):
    ledger = tmp_path / "paper" / "pt.jsonl"
    pm.init(ledger, date(2026, 12, 29))
    fetch, asked = fake([day(date(2026, 12, 1))] + DEC)
    assert len(pm.update(ledger, fetch, at(date(2026, 12, 30)))) == 2
    assert len(pm.update(ledger, fetch, at(date(2026, 12, 31)))) == 1
    assert pm.update(ledger, fetch, at(date(2026, 12, 31))) == []
    assert min(first for _, first, _ in asked) == date(2026, 12, 29)
    assert any("value Rs" in line for line in pm.summary(ledger))


def test_a_day_is_not_recorded_before_the_close_is_final():
    assert pm.last_complete_day(at(date(2026, 12, 30), 12)) == date(2026, 12, 29)
    assert pm.last_complete_day(at(date(2026, 12, 30), 19)) == date(2026, 12, 30)


def test_a_changed_ledger_a_split_like_move_and_a_missing_series_are_refused(tmp_path):
    ledger = tmp_path / "pt.jsonl"
    pm.init(ledger, date(2026, 12, 29))
    pm.update(ledger, fake(DEC[:2])[0], at(date(2026, 12, 30)))
    with pytest.raises(pm.PaperError, match="never overwritten"):
        pm.init(ledger, date(2026, 12, 29))
    split = fake(DEC[:2] + [day(date(2026, 12, 31), 29.0, 100)])[0]
    with pytest.raises(pm.PaperError, match="split"):
        pm.update(ledger, split, at(date(2026, 12, 31)))

    def one_sided(symbol, first, last):
        days = [date(2026, 12, 31), date(2027, 1, 1)]
        if symbol == "GOLDBEES":
            days = days[1:]
        return {d: 100.0 if symbol == "GOLDBEES" else 290.0 for d in days if first <= d <= last}

    with pytest.raises(pm.PaperError, match="only one"):
        pm.update(ledger, one_sided, at(date(2027, 1, 1)))
    lines = ledger.read_text().splitlines()
    record = json.loads(lines[-1])
    record["value"] += 1
    ledger.write_text("\n".join([*lines[:-1], json.dumps(record)]) + "\n")
    with pytest.raises(pm.PaperError, match="changed"):
        pm.read_ledger(ledger)


def test_the_ledger_must_be_outside_a_repository_and_the_cli_works(tmp_path, capsys):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(Exception, match="git repository"):
        pm.init(tmp_path / "repo" / "x.jsonl", date(2026, 12, 29))
    reg = ["--registry", str(tmp_path / "r.sqlite"), "paper-mix"]
    ledger = ["--ledger", str(tmp_path / "l.jsonl")]
    assert main([*reg, "init", *ledger, "--start", "2026-12-29"]) == 0
    assert "no day recorded" in capsys.readouterr().out
    assert main([*reg, "status", *ledger]) == 0


TOKEN = "123456:" + "a" * 35


def telegram_folder(tmp_path, token=TOKEN, chat="42"):
    (tmp_path / "telegram-bot-token").write_text(token + "\n")
    (tmp_path / "telegram-chat-id").write_text(chat + "\n")
    return tmp_path


def test_a_message_is_posted_to_the_one_chat_and_errors_never_show_the_token(tmp_path):
    config = telegram.load_config(telegram_folder(tmp_path))
    assert TOKEN not in repr(config)
    sent = []

    def ok(url, body):
        sent.append((url, body))
        return b'{"ok": true}'

    telegram.send(config, "x" * 5000, post=ok)
    assert sent[0][0].endswith(f"bot{TOKEN}/sendMessage")
    assert b"chat_id=42" in sent[0][1] and sent[0][1].endswith(
        b"text=" + b"x" * telegram.MAX_LENGTH
    )

    def boom(url, body):
        raise OSError(url)

    for post in (boom, lambda u, b: b'{"ok": false}'):
        with pytest.raises(telegram.TelegramError) as caught:
            telegram.send(config, "hello", post=post)
        assert TOKEN not in str(caught.value) and caught.value.__cause__ is None
    with pytest.raises(telegram.TelegramError, match="look right"):
        telegram.load_config(telegram_folder(tmp_path, token="nonsense"))


def test_days_are_reported_once_and_a_failed_send_is_retried_next_time(tmp_path, monkeypatch):
    ledger = tmp_path / "paper" / "pt.jsonl"
    pm.init(ledger, date(2026, 1, 4))
    config_dir = telegram_folder(tmp_path)
    prices = {date(2026, 1, 4): (290.0, 100.0), date(2026, 1, 5): (291.0, 101.0)}

    def fetch(symbol, first, last):
        column = 0 if symbol == "NIFTYBEES" else 1
        return {d: v[column] for d, v in prices.items() if first <= d <= last}

    monkeypatch.setattr(pm, "groww_fetch", lambda: fetch)
    sent, down = [], [True]

    def send(config, text):
        if down[0]:
            raise telegram.TelegramError("down")
        sent.append(text)

    monkeypatch.setattr(telegram, "send", send)
    args = ["paper-mix", "update", "--ledger", str(ledger), "--telegram", str(config_dir)]
    args = ["--registry", str(tmp_path / "r.sqlite"), *args]
    assert main(args) != 0 and len(pm.unsent(ledger)) == 2
    down[0] = False
    assert main(args) == 0 and len(sent) == 1
    assert "2 new day(s)" in sent[0] and "paper buy" in sent[0] and pm.unsent(ledger) == []
    assert main(args) == 0 and len(sent) == 1


def test_a_failed_update_is_reported_without_foreign_error_text(tmp_path, monkeypatch):
    ledger = tmp_path / "paper" / "pt.jsonl"
    pm.init(ledger, date(2026, 1, 4))

    def broken():
        raise RuntimeError("secret-in-url")

    monkeypatch.setattr(pm, "groww_fetch", broken)
    sent = []
    monkeypatch.setattr(telegram, "send", lambda config, text: sent.append(text))
    args = ["--registry", str(tmp_path / "r.sqlite"), "paper-mix", "update"]
    args += ["--ledger", str(ledger), "--telegram", str(telegram_folder(tmp_path))]
    with pytest.raises(RuntimeError):
        main(args)
    assert "FAILED" in sent[0] and "secret" not in sent[0]
