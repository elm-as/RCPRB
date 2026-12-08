"""Pseudo-real-time loop: refit every January on labels the NBER would already have announced."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.rcprb_config import FEATURES, HORIZONS, RcprbModelConfig
from src.core.rcprb_contracts import ProbabilityForecasts, RecessionPanel
from src.features.recession_features import build_horizon_target
from src.modeling.recession_classifiers import predict_recession_block


def list_refit_origins(origins: pd.PeriodIndex, first_origin: str) -> list[tuple[pd.Period, pd.Period]]:
    """(first, last) origin of each yearly block: December to November, the last block cut at the data end."""
    start = pd.Period(first_origin, freq="M")
    last = origins.max()
    blocks = []
    while start <= last:
        blocks.append((start, min(start + 11, last)))
        start += 12
    return blocks


def select_known_training_rows(data: pd.DataFrame, refit_origin: pd.Period, gap: int) -> pd.DataFrame:
    """Rows whose target month is at least `label_lag` months before the refit date (NBER announcement delay)."""
    return data.loc[: refit_origin - gap].dropna(subset=["target"])


def forecast_horizon(panel: RecessionPanel, horizon: int, config: RcprbModelConfig) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Out-of-sample probabilities at one horizon, with yearly term-spread slopes and mean LightGBM gains."""
    target = build_horizon_target(panel.recession, panel.features.index, horizon)
    data = panel.features.assign(target=target)
    blocks, slopes, gains = [], {}, []
    for start, end in list_refit_origins(data.index, config.oos_first_origin):
        train = select_known_training_rows(data, start, horizon + config.label_lag_months)
        probabilities, details = predict_recession_block(train, data.loc[start:end], config)
        blocks.append(probabilities)
        slopes[str(start + 1)[:4]] = details["term_slope"]
        gains.append(details["gains"])
    forecasts = pd.concat(blocks)
    return forecasts, target.reindex(forecasts.index), {"slopes": slopes, "gains": np.mean(gains, axis=0)}


def run_pseudo_real_time(panel: RecessionPanel, config: RcprbModelConfig) -> ProbabilityForecasts:
    """Run every horizon and collect probabilities, outcomes, probit slopes, and LightGBM importances."""
    by_horizon, outcomes, slopes, gains = {}, {}, {}, []
    for horizon in HORIZONS:
        forecasts, target, details = forecast_horizon(panel, horizon, config)
        by_horizon[horizon], outcomes[horizon] = forecasts, target
        slopes[f"h={horizon}"] = details["slopes"]
        gains.append(details["gains"])
    importance = pd.Series(np.mean(gains, axis=0), index=list(FEATURES))
    return ProbabilityForecasts(
        by_horizon=by_horizon,
        outcomes=outcomes,
        lgbm_importance=(100 * importance / importance.sum()).round(2).sort_values(ascending=False),
        probit_slopes=pd.DataFrame(slopes),
    )
