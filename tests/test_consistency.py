"""Report and dashboard must render the same metric numbers the same way."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import report as R
from src import tables as T
from src.views_models import _display_table


def _sample() -> pd.DataFrame:
    return pd.DataFrame([
        {"model": "A_market_value", "mae_log": 0.38164, "mae_eur": 2441858.0,
         "rmse_eur": 3000000.0, "mape_pct": 42.14, "bias_eur": -123.0, "r2_log": 0.545},
        {"model": "oracle_noise_floor", "mae_log": 0.25441, "mae_eur": 1626890.0,
         "rmse_eur": np.nan, "mape_pct": np.nan, "bias_eur": np.nan, "r2_log": np.nan},
    ])


def test_report_and_dashboard_share_number_formatting() -> None:
    table = _sample()
    markdown = R.fmt_metrics(table)
    display = _display_table(table)
    assert "2,441,858" in markdown
    assert display.loc[0, "MAE (EUR)"] == "2,441,858"
    assert display.loc[0, "MAE (log)"] == "0.3816"
    assert "0.3816" in markdown
    assert display.loc[1, "RMSE (EUR)"] == "-"
    assert "oracle" in markdown


def test_format_metrics_keeps_columns_and_applies_labels() -> None:
    out = T.format_metrics(
        _sample(), T.METRIC_SPECS, percent_suffix=True,
        labels={"model": {"A_market_value": "A."}},
        rename={"model": "Model"},
    )
    assert out.loc[0, "Model"] == "A."
    assert out.loc[0, "mape_pct"] == "42.1%"
    assert out.loc[1, "bias_eur"] == "-"
