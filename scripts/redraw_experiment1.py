"""Redraw Experiment 1 plots using existing data with unified style."""

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from mec_repro.plotting_style import (
    setup_plot_style,
    METHOD_COLORS,
    UNIFIED_DPI,
    LINE_WIDTH,
    MARKER_SIZE,
    EDGE_LINE_WIDTH,
    BAR_WIDTH,
    GRID_ALPHA,
    FIGURE_LINEPLOT_3SUBPLOT_ADVANTAGE,
    FIGURE_BARPLOT_3SUBPLOT,
)


def load_csv_data(csv_path: Path) -> list[dict]:
    """Load data from CSV file."""
    rows = []
    with csv_path.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            row['md_count'] = int(row['md_count'])
            row['original_utility_avg'] = float(row['original_utility_avg'])
            row['our_utility_avg'] = float(row['our_utility_avg'])
            row['jtora_utility_avg'] = float(row['jtora_utility_avg'])
            row['nfa_utility_avg'] = float(row['nfa_utility_avg'])
            rows.append(row)
    return rows


def _gain_percent(our: float, baseline: float) -> float:
    return (our - baseline) / max(abs(baseline), 1e-12) * 100.0


def plot_utility_bars(rows: list[dict], fig_path: Path) -> None:
    setup_plot_style()
    levels = ["low", "medium", "high"]
    fig, axes = plt.subplots(1, 3, figsize=FIGURE_BARPLOT_3SUBPLOT, sharey=True)
    width = BAR_WIDTH
    offsets = [-1.5, -0.5, 0.5, 1.5]
    method_specs = [
        ("Original", "original_utility_avg"),
        ("Our", "our_utility_avg"),
        ("JTORA", "jtora_utility_avg"),
        ("NFA", "nfa_utility_avg"),
    ]

    for i, level in enumerate(levels):
        ax = axes[i]
        sub = sorted(
            [r for r in rows if r["resource_level"] == level],
            key=lambda item: item["md_count"],
        )
        x = np.arange(len(sub))
        ordered_md = [r["md_count"] for r in sub]

        for k, (name, key) in enumerate(method_specs):
            y = [row[key] for row in sub]
            color = METHOD_COLORS[name]
            ax.bar(
                x + offsets[k] * width,
                y,
                width=width,
                color=color,
                edgecolor="black",
                linewidth=EDGE_LINE_WIDTH,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(ordered_md)
        ax.set_title(f"{level.capitalize()} Resource")
        ax.set_xlabel("Number of MDs")
        ax.grid(alpha=GRID_ALPHA)

    axes[0].set_ylabel("Average Offloading Utility")
    legend_handles = [
        mpatches.Patch(
            facecolor=METHOD_COLORS[name],
            edgecolor="black",
            linewidth=EDGE_LINE_WIDTH,
            label=name,
        )
        for name, _ in method_specs
    ]
    fig.legend(handles=legend_handles, loc="center left", ncol=1, bbox_to_anchor=(0.01, 0.5), fontsize=9, title="Methods")
    plt.tight_layout(rect=(0.14, 0, 1, 0.92))
    plt.savefig(fig_path, dpi=UNIFIED_DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fig_path}")


def plot_our_advantage_by_baseline(rows: list[dict], out_dir: Path) -> list[Path]:
    setup_plot_style()
    levels = ["low", "medium", "high"]
    baseline_specs = [
        ("original_utility_avg", "Our Advantage vs Original"),
        ("jtora_utility_avg", "Our Advantage vs JTORA"),
        ("nfa_utility_avg", "Our Advantage vs NFA"),
    ]
    level_styles = {
        "low": ("o", "Low"),
        "medium": ("s", "Medium"),
        "high": ("^", "High"),
    }

    fig, axes = plt.subplots(1, 3, figsize=FIGURE_LINEPLOT_3SUBPLOT_ADVANTAGE, sharey=True)

    for i, (baseline_key, title) in enumerate(baseline_specs):
        ax = axes[i]
        for level in levels:
            sub = sorted(
                [r for r in rows if r["resource_level"] == level],
                key=lambda item: item["md_count"],
            )
            x = [r["md_count"] for r in sub]
            gain_vs_baseline = [_gain_percent(r["our_utility_avg"], r[baseline_key]) for r in sub]
            marker, label = level_styles[level]
            ax.plot(x, gain_vs_baseline, marker=marker, markersize=MARKER_SIZE, linewidth=LINE_WIDTH, label=label)

        ax.axhline(0.0, color="gray", linewidth=1.0, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Number of MDs")
        ax.grid(alpha=GRID_ALPHA)

    axes[0].set_ylabel("Improvement of Our (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", ncol=1, bbox_to_anchor=(0.01, 0.5), fontsize=9, title="Resource Level")
    fig.suptitle("Experiment 1: Our Advantage Curves (Combined)")
    fig_path = out_dir / "paper_strict_our_advantage_combined.png"
    plt.tight_layout(rect=(0.14, 0, 1, 0.92))
    plt.savefig(fig_path, dpi=UNIFIED_DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fig_path}")

    return [fig_path]


def main() -> None:
    parser = argparse.ArgumentParser(description="Redraw Experiment 1 plots from archived CSV")
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "experiment1" / "results" / "paper_strict_utility_avg.csv")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiment1" / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_csv_data(args.csv)

    fig_path = args.out_dir / "paper_strict_utility_avg.png"
    plot_utility_bars(rows, fig_path)
    plot_our_advantage_by_baseline(rows, args.out_dir)


if __name__ == "__main__":
    main()
