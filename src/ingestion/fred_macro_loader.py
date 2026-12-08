"""Ingestion of FRED macro-financial series and the Fama-French monthly market return."""

from __future__ import annotations

from pathlib import Path
import io
import zipfile

import numpy as np
import pandas as pd

from src.core.rcprb_config import FRED_SERIES, RcprbPathConfig
from src.core.rcprb_contracts import RcprbDataError

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + ",".join(FRED_SERIES)
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"


def require_file(path: Path, url: str) -> Path:
    """Return the path, or raise with the download command when it is missing."""
    if not path.exists():
        raise RcprbDataError(f'Missing {path.name}. Download with: curl.exe -L -o data/raw/{path.name} "{url}"')
    return path


def read_fred_macro(path: Path) -> pd.DataFrame:
    """Monthly FRED series indexed by period, with a schema check."""
    frame = pd.read_csv(require_file(path, FRED_URL))
    if tuple(frame.columns) != ("observation_date", *FRED_SERIES):
        raise RcprbDataError(f"Unexpected FRED columns: {list(frame.columns)}")
    frame.index = pd.PeriodIndex(pd.to_datetime(frame.pop("observation_date")), freq="M", name="month")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise RcprbDataError("FRED months must be unique and increasing.")
    return carry_forward_missing_releases(frame.astype(float))


def carry_forward_missing_releases(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill a single unpublished month inside a series with the previous value.

    The October 2025 unemployment rate was never published (federal shutdown). Carrying the September value
    forward, instead of interpolating, uses only information available at the time.
    """
    last_valid = frame.apply(lambda col: col.last_valid_index())
    filled = frame.ffill(limit=1)
    for name, last in last_valid.items():
        filled.loc[filled.index > last, name] = np.nan
    return filled


def parse_french_monthly(text: str) -> pd.Series:
    """Total monthly market return (Mkt-RF + RF, decimal) from the first table of the Fama-French CSV."""
    lines = text.splitlines()
    start = next((k for k, line in enumerate(lines) if line.replace(" ", "").startswith(",Mkt-RF")), None)
    if start is None:
        raise RcprbDataError("Fama-French file has no ',Mkt-RF' header.")
    end = next((k for k in range(start + 1, len(lines)) if not lines[k].strip()), len(lines))
    table = pd.read_csv(io.StringIO("\n".join(lines[start:end])), index_col=0)
    table.index = pd.PeriodIndex(pd.to_datetime(table.index.astype(str).str.strip(), format="%Y%m"), freq="M", name="month")
    return (table["Mkt-RF"] + table["RF"]) / 100


def read_market_return(path: Path) -> pd.Series:
    """Read the monthly market return from the Fama-French zip archive."""
    with zipfile.ZipFile(require_file(path, FRENCH_URL)) as archive:
        return parse_french_monthly(archive.read(archive.namelist()[0]).decode("latin-1"))


def load_macro_sources(paths: RcprbPathConfig) -> pd.DataFrame:
    """FRED series plus the market return in one monthly frame."""
    fred = read_fred_macro(paths.fred_csv_path)
    return fred.join(read_market_return(paths.french_monthly_zip_path).rename("market_return"), how="left")
