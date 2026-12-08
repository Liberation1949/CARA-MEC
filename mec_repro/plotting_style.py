"""Unified plotting style configuration for all experiments."""

import matplotlib.pyplot as plt

# Unified style settings
UNIFIED_DPI = 300
UNIFIED_FONT_SIZE = 10
UNIFIED_TITLE_FONT_SIZE = 11
UNIFIED_LABEL_FONT_SIZE = 10
UNIFIED_LEGEND_FONT_SIZE = 9

# Colors for methods (consistent across all experiments)
METHOD_COLORS = {
    "Original": "#1f77b4",      # blue (C0)
    "Our": "#ff7f0e",           # orange (C1)
    "JTORA": "#2ca02c",         # green (C2)
    "NFA": "#d62728",           # red (C3)
}

# Markers for methods
METHOD_MARKERS = {
    "Original": "*",
    "Our": "o",
    "JTORA": "s",
    "NFA": "^",
}

# Hatches for bar charts
METHOD_HATCHES = {
    "Original": "//",
    "Our": "\\\\",
    "JTORA": "xx",
    "NFA": "..",
}

# Line styles
LINE_WIDTH = 2.0
MARKER_SIZE = 7
EDGE_LINE_WIDTH = 0.8
BAR_WIDTH = 0.18

# Grid style
GRID_ALPHA = 0.3

# Figure sizes
FIGURE_LINEPLOT_3SUBPLOT = (12, 3.8)
FIGURE_BARPLOT_3SUBPLOT = (16, 5.8)
FIGURE_LINEPLOT_3SUBPLOT_ADVANTAGE = (16, 5.4)

# Default colors for bar charts (fallback)
DEFAULT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def setup_plot_style():
    """Setup matplotlib style for unified appearance."""
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['font.size'] = UNIFIED_FONT_SIZE
    plt.rcParams['axes.labelsize'] = UNIFIED_LABEL_FONT_SIZE
    plt.rcParams['axes.titlesize'] = UNIFIED_TITLE_FONT_SIZE
    plt.rcParams['xtick.labelsize'] = UNIFIED_FONT_SIZE
    plt.rcParams['ytick.labelsize'] = UNIFIED_FONT_SIZE
    plt.rcParams['legend.fontsize'] = UNIFIED_LEGEND_FONT_SIZE


def get_method_color(method_name: str, fallback_color: str = None) -> str:
    """Get unified color for a method."""
    if fallback_color is not None:
        return fallback_color
    return METHOD_COLORS.get(method_name, fallback_color or DEFAULT_COLORS[0])


def get_method_marker(method_name: str, fallback_marker: str = "o") -> str:
    """Get unified marker for a method."""
    return METHOD_MARKERS.get(method_name, fallback_marker)


def get_method_hatch(method_name: str, fallback_hatch: str = "/") -> str:
    """Get unified hatch for a method in bar charts."""
    return METHOD_HATCHES.get(method_name, fallback_hatch)
