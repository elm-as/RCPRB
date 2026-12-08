"""Probability skill, warning lead times per recession, false-alarm episodes, and the Sahm rule as a detector."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.core.rcprb_config import MODEL_NAMES, RcprbModelConfig
from src.core.rcprb_contracts import ProbabilityForecasts, RcprbEvaluationReport, RecessionPanel


def list_recession_starts(recession: pd.Series) -> list[pd.Period]:
    """First month of each NBER recession (the month after the business-cycle peak)."""
    starts = recession.diff().eq(1)
    return list(recession.index[starts])


def score_probabilities(outcome: pd.Series, probability: pd.Series, base: pd.Series) -> dict[str, float]:
    """AUC, Brier score, Brier skill against the base rate, and log loss on months with a known outcome."""
    known = outcome.notna()
    y, p, b = outcome[known].astype(int), probability[known].clip(1e-6, 1 - 1e-6), base[known]
    brier = brier_score_loss(y, p)
    return {
        "months": int(known.sum()),
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier),
        "brier_skill": float(1 - brier / brier_score_loss(y, b)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def summarize_skill(forecasts: ProbabilityForecasts) -> pd.DataFrame:
    """Skill table per horizon and model."""
    rows = []
    for horizon, frame in forecasts.by_horizon.items():
        outcome = forecasts.outcomes[horizon]
        for model in MODEL_NAMES:
            rows.append({"horizon": horizon, "model": model, **score_probabilities(outcome, frame[model], frame[MODEL_NAMES[0]])})
    table = pd.DataFrame(rows).round(4)
    # The base rate is constant within each year, so its AUC only ranks calendar years and is not reported.
    table.loc[table["model"] == MODEL_NAMES[0], "auc"] = np.nan
    return table


def measure_warning(probability: pd.Series, start: pd.Period, config: RcprbModelConfig) -> dict[str, float]:
    """Peak probability in the months before a recession start, and how early it first crossed each threshold.

    A lead of NaN means the threshold was never reached before the recession began (a missed recession).
    """
    window = probability.loc[start - config.warning_window_months : start - 1]
    result: dict[str, float] = {"peak_probability": round(float(window.max()), 3)}
    for threshold in config.alarm_thresholds:
        crossed = window.index[window >= threshold]
        result[f"lead_months_{int(100 * threshold)}"] = float((start - crossed[0]).n) if len(crossed) else np.nan
    return result


def summarize_events(forecasts: ProbabilityForecasts, panel: RecessionPanel, config: RcprbModelConfig) -> pd.DataFrame:
    """Warning per recession whose whole warning window lies in the out-of-sample period."""
    rows = []
    for horizon, frame in forecasts.by_horizon.items():
        covered = [s for s in list_recession_starts(panel.recession) if s - config.warning_window_months >= frame.index.min()]
        for start in covered:
            rows.extend({"horizon": horizon, "recession_start": str(start), "model": m, **measure_warning(frame[m], start, config)} for m in MODEL_NAMES[1:])
    return pd.DataFrame(rows)


def count_alarm_episodes(alarm: pd.Series) -> int:
    """Number of separate runs of consecutive alarm months."""
    return int((alarm & ~alarm.shift(1, fill_value=False)).sum())


def describe_alarms(probability: pd.Series, quiet: pd.Series, threshold: float) -> dict[str, float]:
    """Alarm months, false alarms (no recession under way or within the window), and the 2022+ episode."""
    alarm = probability >= threshold
    false = alarm & quiet
    recent = probability.index >= pd.Period("2022-01", freq="M")
    return {
        "threshold": threshold, "alarm_months": int(alarm.sum()), "false_alarm_months": int(false.sum()),
        "false_alarm_episodes": count_alarm_episodes(false), "alarm_months_since_2022": int(alarm[recent].sum()),
        "peak_probability_since_2022": round(float(probability[recent].max()), 3),
    }


def summarize_false_alarms(forecasts: ProbabilityForecasts, panel: RecessionPanel, config: RcprbModelConfig) -> pd.DataFrame:
    """False-alarm counts per horizon, model, and threshold."""
    recession = panel.recession
    ahead = pd.concat([recession.shift(-k) for k in range(0, config.warning_window_months + 1)], axis=1).max(axis=1)
    rows = []
    for horizon, frame in forecasts.by_horizon.items():
        quiet = ahead.reindex(frame.index).eq(0)
        for model in MODEL_NAMES[1:]:
            rows.extend({"horizon": horizon, "model": model, **describe_alarms(frame[model], quiet, t)} for t in config.alarm_thresholds)
    return pd.DataFrame(rows)


def summarize_sahm_rule(panel: RecessionPanel, config: RcprbModelConfig) -> pd.DataFrame:
    """First month the lagged Sahm gap reaches the trigger around each recession, relative to its start."""
    trigger = panel.features["sahm_gap"] >= config.sahm_trigger
    first_trigger = trigger & ~trigger.shift(1, fill_value=False)
    rows = []
    for start in list_recession_starts(panel.recession):
        if start < panel.features.index.min() + 12:
            continue
        nearby = first_trigger.loc[start - 12 : start + 12]
        hits = nearby[nearby].index
        rows.append({"recession_start": str(start), "first_trigger": str(hits[0]) if len(hits) else "none",
                     "months_after_start": (hits[0] - start).n if len(hits) else np.nan})
    return pd.DataFrame(rows)


def build_rcprb_evaluation_report(forecasts: ProbabilityForecasts, panel: RecessionPanel, config: RcprbModelConfig) -> RcprbEvaluationReport:
    """Assemble every evaluation table."""
    return RcprbEvaluationReport(
        skill_df=summarize_skill(forecasts),
        events_df=summarize_events(forecasts, panel, config),
        false_alarm_df=summarize_false_alarms(forecasts, panel, config),
        sahm_df=summarize_sahm_rule(panel, config),
    )
