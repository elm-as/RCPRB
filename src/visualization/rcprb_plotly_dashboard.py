"""Standalone HTML5 Plotly recession-probability dashboard for RCPRB."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.rcprb_config import MODEL_NAMES, PlotThemeConfig
from src.core.rcprb_contracts import RcprbVisualizationPayload


def generate_rcprb_dashboard(payload: RcprbVisualizationPayload, theme: PlotThemeConfig, output_path: Path) -> Path:
    """Build a self-contained dashboard: probabilities at each horizon over time, and AUC by horizon."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    horizons = sorted(payload.forecasts.by_horizon)
    fig = make_subplots(
        rows=len(horizons) + 1, cols=1, shared_xaxes=False, vertical_spacing=0.06,
        subplot_titles=[f"P(recession {h} months later), by origin month" for h in horizons] + ["ROC AUC by horizon"],
    )
    for row, horizon in enumerate(horizons, start=1):
        frame = payload.forecasts.by_horizon[horizon]
        for model in MODEL_NAMES[1:]:
            fig.add_trace(go.Scatter(x=frame.index.to_timestamp(), y=frame[model], name=f"{model} (h={horizon})", mode="lines"), row=row, col=1)
        fig.add_trace(go.Scatter(x=frame.index.to_timestamp(), y=payload.forecasts.outcomes[horizon], name=f"Recession at t+{horizon}",
                                 mode="lines", line={"color": "grey", "dash": "dot"}), row=row, col=1)
    skill = payload.evaluation.skill_df
    for model in MODEL_NAMES[1:]:
        part = skill[skill["model"] == model]
        fig.add_trace(go.Bar(x=[f"{h} months" for h in part["horizon"]], y=part["auc"], name=f"AUC {model}"), row=len(horizons) + 1, col=1)
    fig.update_layout(
        title="RCPRB: US Recession Probabilities in Pseudo Real Time, 1980-2026 (FRED, NBER)",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        height=1500,
        barmode="group",
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    return output_path
