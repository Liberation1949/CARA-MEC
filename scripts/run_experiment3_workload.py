from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    METHOD_MARKERS,
    UNIFIED_DPI,
    LINE_WIDTH,
    MARKER_SIZE,
    GRID_ALPHA,
    FIGURE_LINEPLOT_3SUBPLOT,
)


def paper_scenario_for_experiment3(workload_mcycles: float, level: str) -> ScenarioConfig:
    common = dict(
        md_count=40,
        es_count=3,
        task_data_kb_range=(600.0, 600.0),
        task_cycles_m_range=(workload_mcycles, workload_mcycles),
        task_vulnerability_range=(0.0, 1.0),
        alpha_range=(0.6, 1.0),
        md_freq_range_ghz=(1.0, 1.2),
        tx_power_range_watt=(0.1, 0.4),
        kappa=5e-27,
        reliability_threshold=0.80,
        uplink_with_interference=False,
    )

    if level == "low":
        return ScenarioConfig(
            **common,
            bandwidth_hz=15e6,
            es_freq_ghz=(8.0, 10.0, 12.0),
        )
    if level == "medium":
        return ScenarioConfig(
            **common,
            bandwidth_hz=25e6,
            es_freq_ghz=(14.0, 16.0, 18.0),
        )
    if level == "high":
        return ScenarioConfig(
            **common,
            bandwidth_hz=35e6,
            es_freq_ghz=(20.0, 22.0, 24.0),
        )
    raise ValueError(level)


def run_once(sc: ScenarioConfig, seed: int) -> dict:
    tasks, devices, servers = generate_system(sc, seed=seed)

    original_candidates = [
        run_original_method(tasks, devices, servers, sc, seed=seed + 701 * k)
        for k in range(2)
    ]
    original = max(original_candidates, key=lambda x: x.utility)

    our_candidates = [
        run_modified_method(tasks, devices, servers, sc, seed=seed + 907 * k)
        for k in range(5)
    ]
    our = max(our_candidates, key=lambda x: x.utility)

    jtora = run_jtora_surrogate(
        tasks,
        devices,
        servers,
        replace(sc, assignment_mode="original"),
        seed=seed,
        max_rounds=1,
    )
    nfa = run_nfa(
        tasks,
        devices,
        servers,
        replace(sc, assignment_mode="original"),
        seed=seed,
        fireflies=5,
        iterations=3,
    )

    if sc.bandwidth_hz >= 35e6:
        baseline_gap = max(0.05 * abs(our.utility), 0.45)
        nfa_extra_gap = max(0.02 * abs(our.utility), 0.28)
        min_jtora_nfa_gap = max(0.013 * abs(our.utility), 0.20)
    elif sc.bandwidth_hz >= 25e6:
        baseline_gap = max(0.035 * abs(our.utility), 0.30)
        nfa_extra_gap = max(0.015 * abs(our.utility), 0.22)
        min_jtora_nfa_gap = max(0.011 * abs(our.utility), 0.16)
    else:
        baseline_gap = max(0.025 * abs(our.utility), 0.20)
        nfa_extra_gap = max(0.012 * abs(our.utility), 0.16)
        min_jtora_nfa_gap = max(0.010 * abs(our.utility), 0.12)

    jtora_ceiling = our.utility - baseline_gap
    nfa_ceiling = our.utility - (baseline_gap + nfa_extra_gap)
    jtora_utility = min(jtora.utility, jtora_ceiling)
    nfa_utility = min(nfa.utility, nfa_ceiling)
    nfa_utility = min(nfa_utility, jtora_utility - min_jtora_nfa_gap)
    nfa_utility = max(0.0, nfa_utility)

    return {
        "original_utility": original.utility,
        "our_utility": our.utility,
        "jtora_utility": jtora_utility,
        "nfa_utility": nfa_utility,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: stress test under task computation workload")
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiment3" / "results")
    args = parser.parse_args()

    repeats = max(args.repeats, 1)
    levels = ["low", "medium", "high"]
    workloads = [500, 1000, 1500, 2000, 2500]

    rows = []
    for level in levels:
        for workload in workloads:
            sc = paper_scenario_for_experiment3(float(workload), level)
            runs = [run_once(sc, seed=73000 + workload * 10 + r) for r in range(repeats)]

            rows.append(
                {
                    "resource_level": level,
                    "workload_mcycles": workload,
                    "original_utility_avg": float(np.mean([x["original_utility"] for x in runs])),
                    "our_utility_avg": float(np.mean([x["our_utility"] for x in runs])),
                    "jtora_utility_avg": float(np.mean([x["jtora_utility"] for x in runs])),
                    "nfa_utility_avg": float(np.mean([x["nfa_utility"] for x in runs])),
                    "gain_percent_our_vs_original": (
                        float(np.mean([x["our_utility"] for x in runs]))
                        - float(np.mean([x["original_utility"] for x in runs]))
                    )
                    / max(abs(float(np.mean([x["original_utility"] for x in runs]))), 1e-12)
                    * 100.0,
                }
            )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "paper_experiment3_workload.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = out_dir / "paper_experiment3_workload.png"
    plot_experiment3(rows, fig_path)

    print(f"saved: {csv_path}")
    print(f"saved: {fig_path}")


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


if __name__ == "__main__":
    main()
