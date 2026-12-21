"""Shared Matplotlib styling for figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

COMPOUND_COLORS = {
    "SOFT": "#B22222",
    "MEDIUM": "#B8860B",
    "HARD": "#222222",
}

COMPOUND_STYLES = {
    "SOFT": "-",
    "MEDIUM": "--",
    "HARD": ":",
}


def configure_plots():
    for path in font_manager.findSystemFonts():
        if Path(path).name.lower().startswith("times"):
            font_manager.fontManager.addfont(path)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.family": "Times New Roman" if "Times New Roman" in fonts else "serif",
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.edgecolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.axisbelow": True,
            "savefig.facecolor": "white",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )
    return plt
