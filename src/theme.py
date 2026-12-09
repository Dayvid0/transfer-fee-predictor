"""The one palette and ordered categorical series for all dashboard artwork.

Plots, SVGs and page chrome read from here so a colour is defined exactly once.
``ui`` re-exports both names for existing callers.
"""
from __future__ import annotations

PALETTE = {
    "accent": "#22C55E", "accent_soft": "#16A34A", "secondary": "#0EA5E9",
    "warn": "#F59E0B", "danger": "#EF4444", "muted": "#64748B",
    "text": "#E6EDF5", "on_accent": "#04180D",
    "pitch_a": "#0F2A1D", "pitch_b": "#081C13",
    "position": {
        "GK": "#38BDF8", "CB": "#818CF8", "LB": "#A78BFA", "RB": "#A78BFA",
        "DM": "#2DD4BF", "CM": "#34D399", "AM": "#22C55E",
        "LW": "#A3E635", "RW": "#A3E635", "ST": "#FACC15",
    },
}

# Ordered series colours for categorical plotly traces.
SERIES = [PALETTE["accent"], PALETTE["secondary"], PALETTE["warn"],
          PALETTE["muted"], PALETTE["danger"], "#C084FC"]
