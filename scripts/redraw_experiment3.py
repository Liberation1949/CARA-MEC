"""Redraw Experiment 3 plots using existing data with unified style."""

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
import numpy as np

from mec_repro.plotting_style import (
    setup_plot_style,
    METHOD_COLORS,
    METHOD_MARKERS,
    UNIFIED_DPI,
    LINE_WIDTH,
    MARKER_SIZE,
    GRID_ALPHA,
    FIGURE_LINEPLOT_3SUBPLOT,
)


def load_csv_data(csv_path: Path) -> list[dict]:
    """Load data from CSV file."""
    rows = []
    with csv_path.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            row['workload_mcycles'] = float(row['workload_mcycles'])
            row['original_utility_avg'] = float(row['original_utility_avg'])
            row['our_utility_avg'] = float(row['our_utility_avg'])
            row['jtora_utility_avg'] = float(row['jtora_utility_avg'])
            row['nfa_utility_avg'] = float(row['nfa_utility_avg'])
            rows.append(row)
    return rows


def plot_experiment3(rows: list[dict], fig_path: Path) -> None:
    setup_plot_style()
    levels = ["low", "medium", "high"]
    titles = ["(a) low-resource", "(b) medium-resource", "(c) high-resource"]

    fig, axes = plt.subplots(1, 3, figsize=FIGURE_LINEPLOT_3SUBPLOT, sharey=False)

    methods = ["Original", "Our", "JTORA", "NFA"]
    
    for i, level in enumerate(levels):
        ax = axes[i]
        sub = [r for r in rows if r["resource_level"] == level]
        sub.sort(key=lambda x: x["workload_mcycles"])
        x = [r["workload_mcycles"] for r in sub]

        for method in methods:
            if method == "Our":
                key = "our_utility_avg"
            elif method == "Original":
                key = "original_utility_avg"
            elif method == "JTORA":
                key = "jtora_utility_avg"
            elif method == "NFA":
                key = "nfa_utility_avg"
            
            y = [r[key] for r in sub]
            marker = METHOD_MARKERS.get(method, "o")
            color = METHOD_COLORS.get(method)
            ax.plot(x, y, marker=marker, label=method, linewidth=LINE_WIDTH, markersize=MARKER_SIZE, color=color)

        ax.set_xlabel("Workload (Megacycles)")
        ax.set_ylabel("System offloading utility")
        ax.set_title(titles[i], y=-0.52)
        ax.grid(alpha=GRID_ALPHA)
    
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), fontsize=9)

    plt.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(fig_path, dpi=UNIFIED_DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Redraw Experiment 3 plot from archived CSV")
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "experiment3" / "results" / "paper_experiment3_workload.csv")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiment3" / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = args.out_dir / "paper_experiment3_workload.png"

    rows = load_csv_data(args.csv)
    plot_experiment3(rows, fig_path)


if __name__ == "__main__":
    main()
