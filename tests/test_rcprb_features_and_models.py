"""Unit tests for RCPRB ingestion, Sahm gap, release lags, targets, label-announcement lag, and evaluation maths."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.core.rcprb_config import FEATURES, MODEL_NAMES, RcprbModelConfig
from src.core.rcprb_contracts import RecessionPanel
from src.evaluation.recession_evaluation import count_alarm_episodes, list_recession_starts, measure_warning
from src.features.recession_features import build_horizon_target, build_recession_panel, compute_sahm_gap
from src.ingestion.fred_macro_loader import carry_forward_missing_releases, parse_french_monthly
from src.modeling.pseudo_real_time import list_refit_origins, run_pseudo_real_time, select_known_training_rows

FAST = replace(RcprbModelConfig(), sample_start="1960-02", oos_first_origin="1975-12", lgbm_rounds=20)


def _months(n: int, start: str = "1958-01") -> pd.PeriodIndex:
    return pd.period_range(start, periods=n, freq="M", name="month")


def _sources(n: int = 300) -> pd.DataFrame:
    """Synthetic macro data with recessions every 60 months, preceded by an inverted curve."""
    months = _months(n)
    cycle = np.arange(n) % 60
    recession = ((cycle >= 48) & (cycle < 56)).astype(float)
    rng = np.random.default_rng(0)
    noise = lambda scale: rng.normal(0, scale, n)  # noqa: E731
    spread = np.where((cycle >= 36) & (cycle < 48), -0.5, 1.5) + noise(0.8)
    bill = 4 + noise(0.5)
    return pd.DataFrame({
        "USREC": recession, "GS10": bill + spread, "TB3MS": bill, "FEDFUNDS": 4 + np.sin(np.arange(n) / 9) + noise(0.3),
        "BAA": bill + spread + 2 + 0.5 * recession + noise(0.4), "UNRATE": 5 + 2 * recession + noise(0.3),
        "PAYEMS": np.exp(np.linspace(10, 11, n) + noise(0.01)), "INDPRO": np.exp(np.linspace(3, 4, n) - 0.05 * recession + noise(0.02)),
        "HOUST": np.exp(7 - 0.2 * recession + noise(0.1)), "market_return": 0.01 - 0.05 * recession + noise(0.04),
    }, index=months)


def test_carry_forward_fills_single_gaps_but_not_the_tail() -> None:
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan], "b": [1.0, 2.0, 3.0, 4.0]}, index=_months(4))
    filled = carry_forward_missing_releases(frame)
    assert filled["a"].iloc[1] == 1.0
    assert np.isnan(filled["a"].iloc[3])


def test_french_monthly_total_return() -> None:
    text = "x\n,Mkt-RF,SMB,HML,RF\n192607,   2.00,  0,  0,   0.20\n\n"
    series = parse_french_monthly(text)
    assert series.iloc[0] == pytest.approx(0.022)


def test_sahm_gap_rises_with_unemployment() -> None:
    unemployment = pd.Series([4.0] * 15 + [4.6, 4.9, 5.2], index=_months(18))
    gap = compute_sahm_gap(unemployment)
    assert gap.iloc[14] == pytest.approx(0.0)
    assert gap.iloc[-1] == pytest.approx((4.6 + 4.9 + 5.2) / 3 - 4.0)


def test_macro_features_are_lagged_one_month() -> None:
    sources = _sources()
    panel = build_recession_panel(sources, FAST)
    month = panel.features.index[30]
    expected = np.log(sources["PAYEMS"]).diff(6).loc[month - 1]
    assert panel.features.loc[month, "payroll_growth_6m"] == pytest.approx(expected)
    assert list(panel.features.columns) == list(FEATURES)


def test_horizon_target_looks_ahead_exactly_h_months() -> None:
    recession = pd.Series([0, 0, 1, 1, 0], index=_months(5))
    target = build_horizon_target(recession, recession.index, 2)
    assert target.tolist()[:3] == [1, 1, 0]
    assert np.isnan(target.iloc[-1])


def test_training_rows_respect_announcement_lag() -> None:
    data = pd.DataFrame({"target": np.ones(40)}, index=_months(40))
    train = select_known_training_rows(data, data.index[30], 12 + 12)
    assert train.index.max() == data.index[30] - 24


def test_refit_blocks_and_no_future_labels() -> None:
    blocks = list_refit_origins(_months(30, "1980-01"), "1980-12")
    assert blocks[0] == (pd.Period("1980-12", freq="M"), pd.Period("1981-11", freq="M"))
    panel = build_recession_panel(_sources(), FAST)
    base = run_pseudo_real_time(panel, FAST).by_horizon[12]
    changed = panel.recession.copy()
    cutoff = pd.Period("1978-01", freq="M")
    changed.loc[cutoff:] = 1 - changed.loc[cutoff:]
    shocked = run_pseudo_real_time(RecessionPanel(panel.features, changed), FAST).by_horizon[12]
    # The 1976 block (refit Dec 1975) trains on targets up to Dec 1975 - 24 months, all before the change.
    block = slice(pd.Period("1975-12", freq="M"), pd.Period("1976-11", freq="M"))
    pd.testing.assert_frame_equal(base.loc[block], shocked.loc[block])
    assert set(base.columns) == set(MODEL_NAMES)


def test_warning_lead_and_episodes() -> None:
    probability = pd.Series(np.r_[np.zeros(10), [0.35, 0.6, 0.7], np.zeros(5)], index=_months(18))
    start = probability.index[15]
    warning = measure_warning(probability, start, RcprbModelConfig())
    assert warning["lead_months_30"] == 5 and warning["lead_months_50"] == 4
    missed = measure_warning(pd.Series(np.zeros(18), index=_months(18)), start, RcprbModelConfig())
    assert np.isnan(missed["lead_months_30"])
    assert count_alarm_episodes(pd.Series([False, True, True, False, True])) == 2
    assert list_recession_starts(pd.Series([0, 1, 1, 0, 1], index=_months(5))) == [_months(5)[1], _months(5)[4]]
