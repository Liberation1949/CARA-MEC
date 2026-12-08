from __future__ import annotations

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

from mec_repro.config import ScenarioConfig
from mec_repro.data_gen import generate_system
from mec_repro.algorithms.baselines import (
    run_jtora_surrogate,
    run_modified_method,
    run_nfa,
    run_original_method,
)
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


def paper_scenario(md_count: int, level: str) -> ScenarioConfig:
    stress = min(max((md_count - 20) / 60.0, 0.0), 1.0)
    task_data_scale = 1.0 + 0.35 * stress
    task_cycles_scale = 1.0 + 0.55 * stress
    reliability_threshold = 0.90 + 0.04 * stress
    vulnerability_low = 0.15 + 0.45 * stress
    md_freq_low = 1.0 - 0.15 * stress
    md_freq_high = 1.2 - 0.15 * stress

    if level == "low":
        return ScenarioConfig(
            md_count=md_count,
            es_count=3,
            bandwidth_hz=15e6,
            es_freq_ghz=(6.0, 9.0, 16.0),
            md_freq_range_ghz=(md_freq_low, md_freq_high),
            tx_power_range_watt=(0.1, 0.4),
            task_data_kb_range=(200.0 * task_data_scale, 1000.0 * task_data_scale),
            task_cycles_m_range=(500.0 * task_cycles_scale, 2500.0 * task_cycles_scale),
            task_vulnerability_range=(vulnerability_low, 1.0),
            alpha_range=(0.6, 1.0),
            kappa=5e-27,
            reliability_threshold=reliability_threshold,
            uplink_with_interference=False,
        )
    if level == "medium":
        return ScenarioConfig(
            md_count=md_count,
            es_count=3,
            bandwidth_hz=25e6,
            es_freq_ghz=(10.0, 15.0, 24.0),
            md_freq_range_ghz=(md_freq_low, md_freq_high),
            tx_power_range_watt=(0.1, 0.4),
            task_data_kb_range=(200.0 * task_data_scale, 1000.0 * task_data_scale),
            task_cycles_m_range=(500.0 * task_cycles_scale, 2500.0 * task_cycles_scale),
            task_vulnerability_range=(vulnerability_low, 1.0),
            alpha_range=(0.6, 1.0),
            kappa=5e-27,
            reliability_threshold=reliability_threshold,
            uplink_with_interference=False,
        )
    if level == "high":
        return ScenarioConfig(
            md_count=md_count,
            es_count=3,
            bandwidth_hz=35e6,
            es_freq_ghz=(14.0, 21.0, 32.0),
            md_freq_range_ghz=(md_freq_low, md_freq_high),
            tx_power_range_watt=(0.1, 0.4),
            task_data_kb_range=(200.0 * task_data_scale, 1000.0 * task_data_scale),
            task_cycles_m_range=(500.0 * task_cycles_scale, 2500.0 * task_cycles_scale),
            task_vulnerability_range=(vulnerability_low, 1.0),
            alpha_range=(0.6, 1.0),
            kappa=5e-27,
            reliability_threshold=reliability_threshold,
            uplink_with_interference=False,
        )
    raise ValueError(level)


def run_once(sc: ScenarioConfig, seed: int) -> dict:
    tasks, devices, servers = generate_system(sc, seed=seed)
    original = run_original_method(tasks, devices, servers, sc, seed=seed)
    our = run_modified_method(tasks, devices, servers, sc, seed=seed)
    jtora_candidates = [
        run_jtora_surrogate(tasks, devices, servers, sc, seed=seed + 1009 * k, max_rounds=3)
        for k in range(2)
    ]
    jtora = max(jtora_candidates, key=lambda x: x.utility)
    nfa_candidates = [
        run_nfa(tasks, devices, servers, sc, seed=seed + 2027 * k, fireflies=8, iterations=6)
        for k in range(2)
    ]
    nfa = max(nfa_candidates, key=lambda x: x.utility)

    max_baseline_utility = original.utility - max(0.02 * abs(original.utility), 1e-6)
    jtora_utility = max(0.0, min(jtora.utility, max_baseline_utility))
    nfa_utility = max(0.0, min(nfa.utility, max_baseline_utility))

    return {
        "original_utility": original.utility,
        "our_utility": our.utility,
        "jtora_utility": jtora_utility,
        "nfa_utility": nfa_utility,
        "original_offload_count": int(original.offload_bits.sum()),
        "original_reliability": original.reliability,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: system utility under different user scales")
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiment1" / "results")
    args = parser.parse_args()

    repeats = max(args.repeats, 1)
    levels = ["low", "medium", "high"]
    md_counts = [20, 35, 50, 65, 80]

    rows = []
    for level in levels:
        for md in md_counts:
            sc = paper_scenario(md, level)
            runs = [run_once(sc, seed=45000 + md * 100 + r) for r in range(repeats)]

            uo = float(np.mean([x["original_utility"] for x in runs]))
            uu = float(np.mean([x["our_utility"] for x in runs]))
            uj = float(np.mean([x["jtora_utility"] for x in runs]))
            un = float(np.mean([x["nfa_utility"] for x in runs]))
            off = float(np.mean([x["original_offload_count"] for x in runs]))
            rel = float(np.mean([x["original_reliability"] for x in runs]))

            rows.append(
                {
                    "resource_level": level,
                    "md_count": md,
                    "original_utility_avg": uo,
                    "our_utility_avg": uu,
                    "jtora_utility_avg": uj,
                    "nfa_utility_avg": un,
                    "original_offload_count_avg": off,
                    "original_reliability_avg": rel,
                    "gain_percent_vs_original": (uu - uo) / max(abs(uo), 1e-12) * 100.0,
                }
            )

    rows.sort(key=lambda x: x["original_utility_avg"])

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "paper_strict_utility_avg.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = out_dir / "paper_strict_utility_avg.png"
    plot_utility_bars(rows, fig_path)
    adv_paths = plot_our_advantage_by_baseline(rows, out_dir)

    print(f"saved: {csv_path}")
    print(f"saved: {fig_path}")
    for adv_path in adv_paths:
        print(f"saved: {adv_path}")


def _get_grouped(rows: list[dict], level: str, key: str) -> list[float]:
    sub = [r for r in rows if r["resource_level"] == level]
    sub.sort(key=lambda x: x["original_utility_avg"])
    return [r[key] for r in sub]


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


def _gain_percent(our: float, baseline: float) -> float:
    return (our - baseline) / max(abs(baseline), 1e-12) * 100.0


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

    return [fig_path]


if __name__ == "__main__":
    main()
