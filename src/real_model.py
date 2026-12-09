"""Predict real player market value from a player's own statistics.

Target is ``log1p(value_eur)`` from a June-2024 snapshot of 2,570 real players.
Unlike the synthetic pipeline there is **no time axis**, so a chronological
split is impossible; two splits are fitted side by side. Deliberately **not**
features: ``value_eur`` (the target), ``wage_eur`` and ``release_clause_eur``
(the vendor derives them from the value), and ``club`` (unknowable by
construction under the leave-clubs-out split).

``build_fitted`` is the one place that loads, filters and fits both splits;
``build`` keeps the old ``(players, metrics)`` return shape for CLI callers.
Split and estimator definitions live in ``src.real_splits`` and are re-exported
here so existing tests and dashboards keep working.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.real_data import load
from src.real_splits import (  # re-exports
    CATEGORICAL,
    EXCLUDED_ANY,
    EXCLUDED_NUMERIC,
    TEST_FRACTION,
    TARGET,
    Fitted,
    Split,
    clubs_split,
    feature_columns,
    fit_split,
    make_matrix,
    random_split,
)


@dataclass
class RealBundle:
    """The loaded player table, both metric tables and both fitted models."""

    players: pd.DataFrame
    metrics: pd.DataFrame
    fitted_random: Fitted
    fitted_clubs: Fitted


def usable(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows worth modelling: priced, and each player counted once.

    Club-less players (a national team stands in for the club) carry a value of
    0, which makes a percentage error undefined. And the source repeats a player
    once per competition they appear in, so 791 of the 3,001 rows are exact
    copies: only 2,570 players exist, and keeping the copies would weight them.
    """
    priced = frame.loc[frame[TARGET] > 0]
    keep = [c for c in priced.columns if c != "player_id"]
    return priced.drop_duplicates(subset=keep).reset_index(drop=True)


def build_fitted(force: bool = False) -> RealBundle:
    """Load, filter and fit each split exactly once in one place."""
    frame = usable(load(force=force))
    fitted_random = fit_split(frame, random_split(frame))
    fitted_clubs = fit_split(frame, clubs_split(frame))
    return RealBundle(
        players=frame,
        metrics=pd.concat(
            [fitted_random.metrics, fitted_clubs.metrics], ignore_index=True
        ),
        fitted_random=fitted_random,
        fitted_clubs=fitted_clubs,
    )


def build(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compatible wrapper: the player table plus both splits' metrics."""
    bundle = build_fitted(force=force)
    return bundle.players, bundle.metrics


def predict(fitted: Fitted, rows: pd.DataFrame) -> dict:
    """Predicted market value in EUR for one or more player rows."""
    x = fitted.columns.transform(rows)
    names = list(fitted.columns.named_transformers_["num"].feature_names_in_)
    at = [names.index("overall")]
    return {
        "scout": np.expm1(fitted.baseline.predict(x[:, at])),
        "linear": np.expm1(fitted.linear.predict(x)),
        "booster": np.expm1(fitted.booster.predict(x)),
    }


if __name__ == "__main__":
    frame, table = build()
    print(f"{len(frame):,} real players\n")
    print(table.to_string(index=False))
