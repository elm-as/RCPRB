"""Leading-indicator features with release lags, and h-month-ahead recession targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.rcprb_config import FEATURES, RcprbModelConfig
from src.core.rcprb_contracts import RcprbDataError, RecessionPanel


def compute_sahm_gap(unemployment: pd.Series) -> pd.Series:
    """Sahm (2019) gap: 3-month average unemployment minus its lowest 3-month average of the prior 12 months."""
    smoothed = unemployment.rolling(3).mean()
    return smoothed - smoothed.shift(1).rolling(12).min()


def compute_financial_features(sources: pd.DataFrame) -> pd.DataFrame:
    """Market-based features, known at the end of the month without revision."""
    return pd.DataFrame({
        "term_spread": sources["GS10"] - sources["TB3MS"],
        "credit_spread": sources["BAA"] - sources["GS10"],
        "fed_funds_change_12m": sources["FEDFUNDS"].diff(12),
        "stock_return_6m": np.log1p(sources["market_return"]).rolling(6).sum(),
    })


def compute_macro_features(sources: pd.DataFrame, release_lag: int) -> pd.DataFrame:
    """Labour, output, and housing features, shifted because month t data is published in month t + 1."""
    macro = pd.DataFrame({
        "sahm_gap": compute_sahm_gap(sources["UNRATE"]),
        "payroll_growth_6m": np.log(sources["PAYEMS"]).diff(6),
        "industrial_growth_6m": np.log(sources["INDPRO"]).diff(6),
        "housing_starts_change_12m": np.log(sources["HOUST"]).diff(12),
    })
    return macro.shift(release_lag)


def build_recession_panel(sources: pd.DataFrame, config: RcprbModelConfig) -> RecessionPanel:
    """Feature rows from the sample start to the last month where every feature is known."""
    features = pd.concat(
        [compute_financial_features(sources), compute_macro_features(sources, config.macro_release_lag)], axis=1
    )[list(FEATURES)]
    features = features.loc[config.sample_start :].dropna()
    if features.empty:
        raise RcprbDataError("No month has every feature.")
    return RecessionPanel(features=features, recession=sources["USREC"].dropna().astype(int))


def build_horizon_target(recession: pd.Series, origins: pd.PeriodIndex, horizon: int) -> pd.Series:
    """Recession indicator of month t + h for each origin t (NaN when t + h is beyond the data)."""
    return pd.Series(recession.reindex(origins + horizon).to_numpy(), index=origins, name=f"recession_t+{horizon}")
