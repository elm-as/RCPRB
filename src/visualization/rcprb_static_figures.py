"""300 DPI static Matplotlib figures for RCPRB probability paths, skill by horizon, warnings, and false alarms."""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.rcprb_config import HORIZONS, MODEL_NAMES, PlotThemeConfig
from src.core.rcprb_contracts import RcprbVisualizationPayload

FIGURE_FILES: tuple[str, ...] = (
    "rcprb_probability_timeline.png",
    "rcprb_skill_by_horizon.png",
    "rcprb_warnings_false_alarms.png",
)
MAIN_HORIZON = 12


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean macro-research styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")


def _save(fig: plt.Figure, theme: PlotThemeConfig, out_path: Path) -> None:
    """Tight-layout, save at report DPI, and release memory."""
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _model_colors(theme: PlotThemeConfig) -> dict[str, str]:
    """One color per model."""
    return dict(zip(MODEL_NAMES, (theme.slate, theme.navy, theme.amber, theme.teal, theme.violet)))


def _shade_recessions(ax: plt.Axes, recession: pd.Series) -> None:
    """Grey bands over NBER recession months."""
    flags = recession.astype(bool)
    starts = flags & ~flags.shift(1, fill_value=False)
    ends = flags & ~flags.shift(-1, fill_value=False)
    for start, end in zip(flags.index[starts], flags.index[ends]):
        ax.axvspan(start.to_timestamp(), (end + 1).to_timestamp(), color="#94A3B8", alpha=0.3, linewidth=0)


def _plot_timeline(payload: RcprbVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Twelve-month-ahead probabilities over 1980-2026, and the term spread, with NBER recessions."""
    frame = payload.forecasts.by_horizon[MAIN_HORIZON]
    colors = _model_colors(theme)
    fig, axes = plt.subplots(2, 1, figsize=(15.0, 8.0), facecolor=theme.page_bg, sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    recession = payload.panel.recession.loc[frame.index.min() : frame.index.max() + MAIN_HORIZON]
    dates = frame.index.to_timestamp()
    target_dates = (frame.index + MAIN_HORIZON).to_timestamp()
    for ax in axes:
        _shade_recessions(ax, recession)
    for model in MODEL_NAMES[1:]:
        axes[0].plot(target_dates, 100 * frame[model], color=colors[model], linewidth=1.3, label=model)
    for level in (30, 50):
        axes[0].axhline(level, color=theme.crimson, linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("P(recession 12 months later), %")
    axes[0].set_title("Recession Probability 12 Months Ahead, Plotted at the Month It Targets (grey = NBER recessions)", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper center")
    axes[0].set_ylim(0, 112)
    spread = payload.panel.features["term_spread"].reindex(frame.index)
    axes[1].fill_between(dates, spread, 0, where=spread < 0, color=theme.crimson, alpha=0.5, label="Inverted curve")
    axes[1].plot(dates, spread, color=theme.navy, linewidth=1.2, label="10-year minus 3-month yield")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Term spread (pp)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_skill(payload: RcprbVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """AUC and Brier skill score by forecast horizon and model."""
    skill = payload.evaluation.skill_df
    colors = _model_colors(theme)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), facecolor=theme.page_bg)
    pos = np.arange(len(HORIZONS))
    for k, model in enumerate(MODEL_NAMES[1:]):
        part = skill[skill["model"] == model].set_index("horizon").reindex(HORIZONS)
        axes[0].bar(pos + (k - 1.5) * 0.2, part["auc"], width=0.2, color=colors[model], label=model)
        axes[1].bar(pos + (k - 1.5) * 0.2, 100 * part["brier_skill"], width=0.2, color=colors[model], label=model)
    axes[0].axhline(0.5, color=theme.crimson, linestyle="--", linewidth=1.0)
    axes[0].set_ylim(0.4, 1.0)
    axes[0].set_ylabel("ROC AUC")
    axes[0].set_title("Ranking Recession Months (0.5 = coin flip)", fontweight="bold", color=theme.navy)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Brier skill vs base rate (%)")
    axes[1].set_title("Probability Accuracy (> 0 beats the base rate)", fontweight="bold", color=theme.navy)
    for ax in axes:
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{h} months ahead" for h in HORIZONS])
        ax.legend(frameon=False, fontsize=8)
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_warnings(payload: RcprbVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Months of warning at the 30% threshold per recession, and false-alarm months per model (12 months ahead)."""
    events = payload.evaluation.events_df
    events = events[events["horizon"] == MAIN_HORIZON].pivot(index="model", columns="recession_start", values="lead_months_30")
    events = events.reindex(MODEL_NAMES[1:])
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.0), facecolor=theme.page_bg, gridspec_kw={"width_ratios": [1.2, 1]})
    axes[0].imshow(events.fillna(-1).to_numpy(), cmap="Greens", vmin=-4, vmax=18, aspect="auto")
    for (row, col), value in np.ndenumerate(events.to_numpy()):
        label_color = theme.crimson if np.isnan(value) else ("white" if value >= 10 else "black")
        axes[0].text(col, row, "missed" if np.isnan(value) else f"{int(value)} m", ha="center", va="center", fontsize=9, color=label_color)
    axes[0].set_xticks(range(events.shape[1]))
    axes[0].set_xticklabels([f"Recession\n{c}" for c in events.columns], fontsize=8)
    axes[0].set_yticks(range(events.shape[0]))
    axes[0].set_yticklabels(events.index, fontsize=8)
    axes[0].set_title("Warning Lead Time: First Month Above 30% (12 months ahead)", fontweight="bold", color=theme.navy, fontsize=10.5)
    alarms = payload.evaluation.false_alarm_df
    alarms = alarms[alarms["horizon"] == MAIN_HORIZON].set_index(["model", "threshold"])
    pos = np.arange(len(MODEL_NAMES) - 1)
    for offset, threshold, color in ((-0.2, 0.3, theme.amber), (0.2, 0.5, theme.crimson)):
        values = [alarms.loc[(m, threshold), "false_alarm_months"] for m in MODEL_NAMES[1:]]
        recent = [alarms.loc[(m, threshold), "alarm_months_since_2022"] for m in MODEL_NAMES[1:]]
        axes[1].bar(pos + offset, values, width=0.4, color=color, alpha=0.85, label=f"False-alarm months, threshold {int(100 * threshold)}%")
        axes[1].scatter(pos + offset, recent, color="black", marker="D", s=18, zorder=3)
    axes[1].scatter([], [], color="black", marker="D", s=18, label="Alarm months since 2022 (no recession)")
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels([textwrap.fill(m, 14) for m in MODEL_NAMES[1:]], fontsize=8)
    axes[1].set_ylabel("Months, 1980-2026")
    axes[1].set_title("False Alarms (no recession within 18 months)", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    _style_axis(axes[1], theme)
    axes[0].grid(False)
    _save(fig, theme, out_path)


def render_rcprb_figures(payload: RcprbVisualizationPayload, theme: PlotThemeConfig, images_dir: Path) -> tuple[Path, ...]:
    """Render all RCPRB static figures at 300 DPI and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    renderers = (_plot_timeline, _plot_skill, _plot_warnings)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    for renderer, path in zip(renderers, paths):
        renderer(payload, theme, path)
    return paths
