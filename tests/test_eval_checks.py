import math
import statistics
from datetime import date

from svetrix_lab.evaluation.checks import (
    check_costs_applied,
    check_filter_effective,
    compare_reported,
    periods_per_year,
    recompute_metrics,
)

DAYS = [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 5)]
PNLS = [100, -50, 200]


def test_recompute_known_answers():
    m = recompute_metrics(DAYS, PNLS)
    assert m.n == 3 and m.total_paise == 250
    assert math.isclose(m.mean_paise, 250 / 3)
    assert m.median_paise == 100.0
    assert math.isclose(m.hit_rate, 2 / 3)
    assert m.max_drawdown_paise == 50  # 100 falls to 50 before rising
    assert math.isclose(m.periods_per_year, 2 / (4 / 365.25))
    expected = statistics.fmean(PNLS) / statistics.stdev(PNLS) * math.sqrt(m.periods_per_year)
    assert math.isclose(m.sharpe, expected)


def test_periods_per_year_uses_real_spacing_not_a_fixed_factor():
    weekly = [date(2026, 1, 5 + 7 * i) for i in range(1)] + [date(2026, 1, 12), date(2026, 1, 19)]
    assert math.isclose(periods_per_year(weekly), 2 / (14 / 365.25))
    assert periods_per_year(weekly[:2]) is None


def test_wrong_annualisation_is_caught():
    m = recompute_metrics(DAYS, PNLS)
    inflated = m.sharpe * 4.5  # the MemGuard-Alpha style error
    bad = compare_reported({"sharpe": inflated, "mean_paise": m.mean_paise}, m)
    assert len(bad) == 1 and bad[0].startswith("sharpe")


def test_matching_and_uncomputable_reports():
    m = recompute_metrics(DAYS, PNLS)
    assert compare_reported({"total_paise": 250, "hit_rate": 2 / 3}, m) == []
    assert compare_reported({"nonsense": 1}, m) == ["nonsense: cannot be recomputed"]


def test_costs_not_applied_is_vetoed():
    assert check_costs_applied(1000, 1000, 4) is not None
    assert check_costs_applied(1000, 900, 4) is None
    assert check_costs_applied(1000, 1000, 0) is None


def test_no_op_filter_is_vetoed():
    days = {date(2026, 1, 5), date(2026, 1, 6)}
    assert "no-op" in check_filter_effective(days, set(days))
    assert check_filter_effective(set(), days) == "filter selects no days"
    assert check_filter_effective({date(2026, 1, 5)}, days) is None
