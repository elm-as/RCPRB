"""End-to-end CLI orchestrator for RCPRB: US recession probabilities in pseudo real time, 1980-2026."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.rcprb_config import FEATURES, MODEL_NAMES, RcprbPipelineConfig
from src.core.rcprb_contracts import RcprbVisualizationPayload
from src.evaluation.recession_evaluation import build_rcprb_evaluation_report
from src.features.recession_features import build_recession_panel
from src.ingestion.fred_macro_loader import load_macro_sources
from src.modeling.pseudo_real_time import run_pseudo_real_time
from src.visualization.rcprb_plotly_dashboard import generate_rcprb_dashboard
from src.visualization.rcprb_static_figures import FIGURE_FILES, MAIN_HORIZON, render_rcprb_figures


def _skill(frame, key: tuple[int, str], column: str) -> float:
    """One value from the skill table keyed by (horizon, model)."""
    horizon, model = key
    return float(frame[(frame["horizon"] == horizon) & (frame["model"] == model)][column].iloc[0])


def _count_missed(events, model: str) -> int:
    """Recessions with no 30% warning, 12 months ahead."""
    part = events[(events["horizon"] == MAIN_HORIZON) & (events["model"] == model)]
    return int(part["lead_months_30"].isna().sum())


def _serialize_results(payload: RcprbVisualizationPayload, config: RcprbPipelineConfig) -> dict:
    """Serialize the sample, skill, warnings, false alarms, Sahm rule, and model diagnostics."""
    panel, forecasts, evaluation = payload.panel, payload.forecasts, payload.evaluation
    skill, events, alarms = evaluation.skill_df, evaluation.events_df, evaluation.false_alarm_df
    frame = forecasts.by_horizon[MAIN_HORIZON]
    recent = alarms[(alarms["horizon"] == MAIN_HORIZON) & (alarms["threshold"] == 0.5)].set_index("model")
    return {
        "project": "RCPRB",
        "dataset": {
            "sources": "FRED (USREC, GS10, TB3MS, FEDFUNDS, BAA, UNRATE, PAYEMS, INDPRO, HOUST) and the Fama-French market return",
            "feature_months": f"{panel.features.index.min()} to {panel.features.index.max()}",
            "n_feature_months": len(panel.features),
            "oos_origins": f"{frame.index.min()} to {frame.index.max()}",
            "features": FEATURES,
        },
        "primary_kpis": {
            "term_probit_auc_12m": _skill(skill, (12, MODEL_NAMES[1]), "auc"),
            "lgbm_auc_12m": _skill(skill, (12, MODEL_NAMES[4]), "auc"),
            "lgbm_auc_3m": _skill(skill, (3, MODEL_NAMES[4]), "auc"),
            "lgbm_brier_skill_3m": _skill(skill, (3, MODEL_NAMES[4]), "brier_skill"),
            "term_probit_brier_skill_12m": _skill(skill, (12, MODEL_NAMES[1]), "brier_skill"),
            "term_probit_missed_recessions_12m_30pct": _count_missed(events, MODEL_NAMES[1]),
            "lgbm_missed_recessions_12m_30pct": _count_missed(events, MODEL_NAMES[4]),
            "term_probit_peak_since_2022": float(recent.loc[MODEL_NAMES[1], "peak_probability_since_2022"]),
            "term_probit_alarm_months_since_2022_50pct": int(recent.loc[MODEL_NAMES[1], "alarm_months_since_2022"]),
            "sahm_mean_months_after_start": float(evaluation.sahm_df["months_after_start"].mean()),
        },
        "skill": skill.to_dict(orient="records"),
        "warnings": events.to_dict(orient="records"),
        "false_alarms": alarms.to_dict(orient="records"),
        "sahm_rule": evaluation.sahm_df.to_dict(orient="records"),
        "lightgbm_feature_gain_pct": forecasts.lgbm_importance.to_dict(),
        "term_spread_probit_slope_by_year": forecasts.probit_slopes.round(4).to_dict(orient="index"),
        "latest_probabilities_12m": frame.tail(6).round(4).rename(index=str).to_dict(orient="index"),
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_rcprb_pipeline(config: RcprbPipelineConfig) -> dict:
    """Run all five RCPRB stages and export JSON, PNG, and HTML artifacts."""
    print("[1/5] Loading FRED macro-financial series and the Fama-French market return...")
    sources = load_macro_sources(config.paths)

    print("[2/5] Building 8 leading indicators with release lags (1960 onwards)...")
    panel = build_recession_panel(sources, config.model)

    print("[3/5] Yearly refits on NBER-announced labels, horizons 3, 6 and 12 months...")
    forecasts = run_pseudo_real_time(panel, config.model)

    print("[4/5] Skill, warning lead times, false alarms, Sahm rule, figures and dashboard...")
    evaluation = build_rcprb_evaluation_report(forecasts, panel, config.model)
    payload = RcprbVisualizationPayload(panel=panel, forecasts=forecasts, evaluation=evaluation)
    render_rcprb_figures(payload, config.theme, config.paths.images_dir)
    generate_rcprb_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[5/5] Serializing artifacts/results.json...")
    output = _serialize_results(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    return output


def main() -> None:
    """CLI entrypoint for RCPRB."""
    config = RcprbPipelineConfig.create_default(Path(__file__).resolve().parent)
    kpis = execute_rcprb_pipeline(config)["primary_kpis"]
    print(
        f"Completed RCPRB | AUC 12m term probit={kpis['term_probit_auc_12m']:.3f} LightGBM={kpis['lgbm_auc_12m']:.3f} "
        f"| AUC 3m LightGBM={kpis['lgbm_auc_3m']:.3f} | term probit peak since 2022={kpis['term_probit_peak_since_2022']:.2f}"
    )


if __name__ == "__main__":
    main()
