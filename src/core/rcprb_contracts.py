"""Immutable domain contracts and custom exception for RCPRB."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class RcprbDataError(ValueError):
    """Raised when a source file is missing or fails schema checks."""


@dataclass(frozen=True)
class RecessionPanel:
    """Features known at the end of month t and the NBER recession indicator by month."""

    features: pd.DataFrame
    recession: pd.Series


@dataclass(frozen=True)
class ProbabilityForecasts:
    """Out-of-sample recession probabilities: one frame per horizon (rows = origins, columns = models)."""

    by_horizon: dict[int, pd.DataFrame]
    outcomes: dict[int, pd.Series]
    lgbm_importance: pd.Series
    probit_slopes: pd.DataFrame


@dataclass(frozen=True)
class RcprbEvaluationReport:
    """Skill scores, warning lead times per recession, false alarms, and the Sahm rule check."""

    skill_df: pd.DataFrame
    events_df: pd.DataFrame
    false_alarm_df: pd.DataFrame
    sahm_df: pd.DataFrame


@dataclass(frozen=True)
class RcprbVisualizationPayload:
    """Read-only bundle consumed by static PNG figures and the Plotly dashboard."""

    panel: RecessionPanel
    forecasts: ProbabilityForecasts
    evaluation: RcprbEvaluationReport
