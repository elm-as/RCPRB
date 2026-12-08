"""Frozen configuration dataclasses, feature registry, horizons, and model settings for RCPRB."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

FRED_SERIES: tuple[str, ...] = ("USREC", "GS10", "TB3MS", "FEDFUNDS", "BAA", "UNRATE", "PAYEMS", "INDPRO", "HOUST")
# Feature code -> description. Macro series are lagged one month for their release delay.
FEATURES: dict[str, str] = {
    "term_spread": "10-year minus 3-month Treasury yield",
    "credit_spread": "Moody's BAA minus 10-year Treasury yield",
    "fed_funds_change_12m": "12-month change in the fed funds rate",
    "stock_return_6m": "6-month log return of the US market",
    "sahm_gap": "Unemployment 3-month average minus its 12-month low",
    "payroll_growth_6m": "6-month log growth of payrolls",
    "industrial_growth_6m": "6-month log growth of industrial production",
    "housing_starts_change_12m": "12-month log change of housing starts",
}
FINANCIAL_FEATURES: tuple[str, ...] = ("term_spread", "credit_spread", "fed_funds_change_12m", "stock_return_6m")
MODEL_NAMES: tuple[str, ...] = (
    "Base rate",
    "Probit, term spread",
    "Probit, financial",
    "Logit, all features",
    "LightGBM, all features",
)
HORIZONS: tuple[int, ...] = (3, 6, 12)


@dataclass(frozen=True)
class RcprbPathConfig:
    """Filesystem paths for the FRED and Fama-French files, artifacts, and figures."""

    project_root: Path
    fred_csv_path: Path
    french_monthly_zip_path: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path
    dashboard_html_path: Path


@dataclass(frozen=True)
class RcprbModelConfig:
    """Sample calendar, label and release lags, model settings, and alarm threshold."""

    sample_start: str = "1960-02"
    oos_first_origin: str = "1979-12"
    macro_release_lag: int = 1
    label_lag_months: int = 12
    logit_c: float = 1.0
    lgbm_rounds: int = 200
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 7
    lgbm_min_child_samples: int = 20
    alarm_thresholds: tuple[float, ...] = (0.3, 0.5)
    sahm_trigger: float = 0.5
    warning_window_months: int = 18
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Macro research palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    violet: str = "#7C3AED"
    dpi: int = 300


@dataclass(frozen=True)
class RcprbPipelineConfig:
    """Master immutable configuration for RCPRB."""

    paths: RcprbPathConfig
    model: RcprbModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> RcprbPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        raw = root / "data" / "raw"
        artifacts = root / "artifacts"
        paths = RcprbPathConfig(
            project_root=root,
            fred_csv_path=raw / "fred_macro.csv",
            french_monthly_zip_path=raw / "ff_factors_monthly.zip",
            artifacts_dir=artifacts,
            images_dir=root / "images",
            results_json_path=artifacts / "results.json",
            dashboard_html_path=artifacts / "dashboard.html",
        )
        return cls(paths=paths, model=RcprbModelConfig(), theme=PlotThemeConfig())
