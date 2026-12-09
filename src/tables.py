"""One formatter for the metric columns shared by report and dashboard.

A spec map names the columns to format: a format string, a callable, or ``EUR``
for the caller's euro formatter. The presentation choices (NA sentinel, percent
suffix, value labels and column renames) are options, so each surface keeps its
own wording while the numbers are rendered in exactly one place.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import pandas as pd

EUR_FMT = "{:,.0f}"
EUR = "eur"  # spec sentinel: use the caller's euro formatter

# The six synthetic-pipeline metrics, keyed by their raw column names.
METRIC_SPECS: dict[str, str] = {
    "mae_log": "{:.4f}",
    "mae_eur": EUR,
    "rmse_eur": EUR,
    "mape_pct": "{:.1f}",
    "bias_eur": EUR,
    "r2_log": "{:.3f}",
}

# The real-player stack reports `r2` rather than `r2_log`, and no RMSE/bias.
REAL_METRIC_SPECS: dict[str, str] = {
    "mae_eur": EUR,
    "mape_pct": "{:.1f}",
    "r2": "{:.3f}",
    "mae_log": "{:.4f}",
}


def format_metrics(
    table: pd.DataFrame,
    specs: Mapping[str, str | Callable[[float], str]],
    *,
    eur: Callable[[float], str] = EUR_FMT.format,
    na: str = "-",
    percent_suffix: bool = False,
    labels: Mapping[str, Mapping[object, str]] | None = None,
    rename: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Return a copy with metric columns formatted and labels applied."""
    out = table.copy()
    for column, spec in specs.items():
        if column not in out.columns:
            continue
        if spec == EUR:
            fmt = eur
        elif isinstance(spec, str):
            fmt = spec.format
        else:
            fmt = spec

        def render(value, _fmt=fmt, _column=column):
            if pd.isna(value):
                return na
            text = _fmt(value)
            if percent_suffix and _column.endswith("_pct"):
                return f"{text}%"
            return text

        out[column] = out[column].map(render)

    for column, mapping in (labels or {}).items():
        if column in out.columns:
            out[column] = out[column].map(lambda value: mapping.get(value, value))
    return out.rename(columns=rename or {})
