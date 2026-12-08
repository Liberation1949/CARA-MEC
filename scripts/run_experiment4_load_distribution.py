from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev
import sys
from typing import Any, Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mec_repro.config import BPSOConfig, ScenarioConfig
from mec_repro.data_gen import generate_system
from mec_repro.algorithms.assignment import build_assignment
from mec_repro.algorithms.bpso_offloading import run_bpso
from mec_repro.algorithms.resource_allocation import optimal_resource_allocation
from mec_repro.metrics.load_balance import compute_assignment_load_metrics
from mec_repro.models import EdgeServer, MobileDevice, Task, evaluate_policy


METHODS = [
    ("Baseline-RR", "rr", "C0", "*"),
    ("Baseline-CARA", "cara", "C1", "o"),
]
LEVELS = ["low", "medium", "high"]
MD_COUNTS = [20, 35, 50, 65, 80]
EPS = 1e-12


def paper_scenario(md_count: int, level: str) -> ScenarioConfig:
    stress = min(max((md_count - 20) / 60.0, 0.0), 1.0)
    task_data_scale = 1.0 + 0.35 * stress
    task_cycles_scale = 1.0 + 0.55 * stress
    reliability_threshold = 0.90 + 0.04 * stress
    vulnerability_low = 0.15 + 0.45 * stress
    md_freq_low = 1.0 - 0.15 * stress
    md_freq_high = 1.2 - 0.15 * stress

    common = dict(
        md_count=md_count,
        es_count=3,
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

    if level == "low":
        return ScenarioConfig(**common, bandwidth_hz=15e6, es_freq_ghz=(6.0, 9.0, 16.0))
    if level == "medium":
        return ScenarioConfig(**common, bandwidth_hz=25e6, es_freq_ghz=(10.0, 15.0, 24.0))
    if level == "high":
        return ScenarioConfig(**common, bandwidth_hz=35e6, es_freq_ghz=(14.0, 21.0, 32.0))
    raise ValueError(level)


def reliability_penalized_utility(utility: float, reliability: float, sc: ScenarioConfig) -> float:
    if reliability < sc.reliability_threshold:
        return utility - 1000.0 * (sc.reliability_threshold - reliability)
    return utility


def evaluate_solution(
    tasks: List[Task],
    devices: List[MobileDevice],
    servers: List[EdgeServer],
    offload_bits: np.ndarray,
    sc: ScenarioConfig,
    assignment_mode: str,
) -> Dict[str, Any]:
    assignment = build_assignment(
        tasks=tasks,
        devices=devices,
        servers=servers,
        offload_bits=offload_bits,
        lambda_ref=sc.lambda_ref,
        f_ref_ghz=sc.f_ref_ghz,
        mode=assignment_mode,
    )
    allocation = optimal_resource_allocation(tasks, devices, servers, assignment)
    utility, reliability = evaluate_policy(
        tasks=tasks,
        devices=devices,
        servers=servers,
        offload_bits=offload_bits,
        assignment=assignment,
        allocation_ghz=allocation,
        bandwidth_hz=sc.bandwidth_hz,
        noise_watt=sc.noise_watt,
        gamma=sc.bit_error_rate_gamma,
        kappa=sc.kappa,
        lambda_ref=sc.lambda_ref,
        f_ref_ghz=sc.f_ref_ghz,
        include_interference=sc.uplink_with_interference,
    )
    load_metrics = compute_assignment_load_metrics(tasks, servers, assignment)
    return {
        "assignment": assignment,
        "allocation": allocation,
        "utility": utility,
        "penalized_utility": reliability_penalized_utility(utility, reliability, sc),
        "reliability": reliability,
        "feasible": reliability >= sc.reliability_threshold,
        "load_metrics": load_metrics,
        "offload_count": int(offload_bits.sum()),
    }


def add_load_columns(row: Dict[str, Any], servers: List[EdgeServer], solution: Dict[str, Any]) -> None:
    load_metrics = solution["load_metrics"]
    for server in servers:
        row[f"raw_load_s{server.id}"] = load_metrics.raw_loads_mcycles.get(server.id, 0.0)
        row[f"norm_load_s{server.id}"] = load_metrics.normalized_loads_s.get(server.id, 0.0)


def make_base_row(
    resource_level: str,
    md_count: int,
    repeat: int,
    seed: int,
    method_label: str,
    method_mode: str,
    sc: ScenarioConfig,
    solution: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "resource_level": resource_level,
        "md_count": md_count,
        "repeat": repeat,
        "seed": seed,
        "method": method_label,
        "assignment_mode": method_mode,
        "utility": solution["utility"],
        "penalized_utility": solution["penalized_utility"],
        "reliability": solution["reliability"],
        "feasible": int(solution["feasible"]),
        "reliability_threshold": sc.reliability_threshold,
        "offload_count": solution["offload_count"],
        "load_imbalance_index": solution["load_metrics"].imbalance_index,
    }


def run_end_to_end_case(
    tasks: List[Task],
    devices: List[MobileDevice],
    servers: List[EdgeServer],
    sc: ScenarioConfig,
    seed: int,
    method_mode: str,
    particles: int,
    iterations: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    bpso_result = run_bpso(
        tasks=tasks,
        devices=devices,
        servers=servers,
        sc=replace(sc, assignment_mode=method_mode),
        bc=BPSOConfig(seed=seed, particles=particles, iterations=iterations),
    )
    solution = evaluate_solution(
        tasks=tasks,
        devices=devices,
        servers=servers,
        offload_bits=bpso_result.offload_bits,
        sc=sc,
        assignment_mode=method_mode,
    )
    return bpso_result.offload_bits, solution


def group_rows(rows: Iterable[Dict[str, Any]], keys: Tuple[str, ...]) -> Dict[Tuple[Any, ...], List[Dict[str, Any]]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    return groups


def _std(values: List[float]) -> float:
    return pstdev(values) if len(values) > 1 else 0.0


def summarize_by_method(rows: List[Dict[str, Any]], group_keys: Tuple[str, ...]) -> List[Dict[str, Any]]:
    summary_rows: List[Dict[str, Any]] = []
    metrics = [
        "utility",
        "penalized_utility",
        "reliability",
        "offload_count",
        "load_imbalance_index",
        "feasible",
    ]
    load_columns = sorted(
        {
            key
            for row in rows
            for key in row.keys()
            if key.startswith("raw_load_s") or key.startswith("norm_load_s")
        }
    )

    for group_key, group in sorted(group_rows(rows, group_keys).items()):
        out = {name: value for name, value in zip(group_keys, group_key)}
        for metric in metrics + load_columns:
            values = [float(row[metric]) for row in group]
            out[f"{metric}_mean"] = mean(values)
            out[f"{metric}_std"] = _std(values)
        summary_rows.append(out)
    return summary_rows


def build_e2e_pair_rows(e2e_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pair_rows: List[Dict[str, Any]] = []
    grouped = group_rows(e2e_rows, ("resource_level", "md_count", "repeat", "seed"))
    for (level, md_count, repeat, seed), group in sorted(grouped.items()):
        by_method = {row["method"]: row for row in group}
        rr = by_method.get("Baseline-RR")
        cara = by_method.get("Baseline-CARA")
        if rr is None or cara is None:
            continue
        reduction = (rr["load_imbalance_index"] - cara["load_imbalance_index"]) / max(rr["load_imbalance_index"], EPS) * 100.0
        utility_gain = (cara["utility"] - rr["utility"]) / max(abs(rr["utility"]), EPS) * 100.0
        pair_rows.append(
            {
                "resource_level": level,
                "md_count": md_count,
                "repeat": repeat,
                "seed": seed,
                "rr_load_imbalance_index": rr["load_imbalance_index"],
                "cara_load_imbalance_index": cara["load_imbalance_index"],
                "imbalance_reduction_percent": reduction,
                "cara_lower_imbalance": int(cara["load_imbalance_index"] < rr["load_imbalance_index"]),
                "rr_utility": rr["utility"],
                "cara_utility": cara["utility"],
                "utility_gain_percent": utility_gain,
                "rr_reliability": rr["reliability"],
                "cara_reliability": cara["reliability"],
                "rr_offload_count": rr["offload_count"],
                "cara_offload_count": cara["offload_count"],
            }
        )
    return pair_rows


def build_replay_pair_rows(replay_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pair_rows: List[Dict[str, Any]] = []
    grouped = group_rows(replay_rows, ("resource_level", "md_count", "repeat", "seed", "mask_source"))
    for (level, md_count, repeat, seed, mask_source), group in sorted(grouped.items()):
        by_assignment = {row["assignment_method"]: row for row in group}
        rr = by_assignment.get("Baseline-RR")
        cara = by_assignment.get("Baseline-CARA")
        if rr is None or cara is None:
            continue
        reduction = (rr["load_imbalance_index"] - cara["load_imbalance_index"]) / max(rr["load_imbalance_index"], EPS) * 100.0
        pair_rows.append(
            {
                "resource_level": level,
                "md_count": md_count,
                "repeat": repeat,
                "seed": seed,
                "mask_source": mask_source,
                "rr_load_imbalance_index": rr["load_imbalance_index"],
                "cara_load_imbalance_index": cara["load_imbalance_index"],
                "imbalance_reduction_percent": reduction,
                "cara_lower_imbalance": int(cara["load_imbalance_index"] < rr["load_imbalance_index"]),
                "rr_utility": rr["utility"],
                "cara_utility": cara["utility"],
            }
        )
    return pair_rows


def summarize_pairs(pair_rows: List[Dict[str, Any]], group_keys: Tuple[str, ...]) -> List[Dict[str, Any]]:
    summary_rows: List[Dict[str, Any]] = []
    metric_keys = [
        "rr_load_imbalance_index",
        "cara_load_imbalance_index",
        "imbalance_reduction_percent",
        "cara_lower_imbalance",
        "rr_utility",
        "cara_utility",
    ]
    optional_metric_keys = [
        "utility_gain_percent",
        "rr_reliability",
        "cara_reliability",
        "rr_offload_count",
        "cara_offload_count",
    ]

    for group_key, group in sorted(group_rows(pair_rows, group_keys).items()):
        out = {name: value for name, value in zip(group_keys, group_key)}
        for metric in metric_keys + [m for m in optional_metric_keys if m in group[0]]:
            values = [float(row[metric]) for row in group]
            suffix = "rate" if metric == "cara_lower_imbalance" else "mean"
            out[f"{metric}_{suffix}"] = mean(values)
            out[f"{metric}_std"] = _std(values)
        summary_rows.append(out)
    return summary_rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_load_imbalance(summary_rows: List[Dict[str, Any]], fig_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=False)

    for idx, level in enumerate(LEVELS):
        ax = axes[idx]
        for method_label, _, color, marker in METHODS:
            sub = [
                row
                for row in summary_rows
                if row["resource_level"] == level and row["method"] == method_label
            ]
            sub.sort(key=lambda row: row["md_count"])
            x = [row["md_count"] for row in sub]
            y = [row["load_imbalance_index_mean"] for row in sub]
            y_std = [row["load_imbalance_index_std"] for row in sub]
            ax.plot(x, y, marker=marker, linewidth=2.0, markersize=6, color=color, label=method_label)
            if x:
                ax.fill_between(
                    x,
                    [max(0.0, a - b) for a, b in zip(y, y_std)],
                    [a + b for a, b in zip(y, y_std)],
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                )
        ax.set_title(f"{level.capitalize()} Resource")
        ax.set_xlabel("Number of MDs")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Load Imbalance Index")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04), fontsize=8)
    fig.suptitle("Load imbalance index under different user scales")
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(fig_path, dpi=260, bbox_inches="tight")
    plt.close()


def plot_representative_load_distribution(e2e_rows: List[Dict[str, Any]], fig_path: Path) -> None:
    sub = [
        row
        for row in e2e_rows
        if row["resource_level"] == "medium" and int(row["md_count"]) == 80
    ]
    if not sub:
        return

    server_ids = sorted(
        int(key.replace("norm_load_s", ""))
        for key in sub[0].keys()
        if key.startswith("norm_load_s")
    )
    x = np.arange(len(server_ids))
    width = 0.32

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for idx, (method_label, _, color, _) in enumerate(METHODS):
        method_rows = [row for row in sub if row["method"] == method_label]
        y = [mean([float(row[f"norm_load_s{sid}"]) for row in method_rows]) for sid in server_ids]
        offset = (idx - 0.5) * width
        ax.bar(x + offset, y, width=width, label=method_label, color=color, edgecolor="black", linewidth=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Server {sid + 1}" for sid in server_ids])
    ax.set_ylabel("Normalized Load (s)")
    ax.set_xlabel("Edge Server")
    ax.set_title("Normalized load distribution across edge servers in a representative scenario")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=260, bbox_inches="tight")
    plt.close()


def plot_imbalance_utility_scatter(e2e_rows: List[Dict[str, Any]], fig_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for method_label, _, color, marker in METHODS:
        sub = [row for row in e2e_rows if row["method"] == method_label]
        ax.scatter(
            [row["load_imbalance_index"] for row in sub],
            [row["utility"] for row in sub],
            label=method_label,
            color=color,
            marker=marker,
            alpha=0.72,
            s=28,
        )
    ax.set_xlabel("Load Imbalance Index")
    ax.set_ylabel("System Utility")
    ax.set_title("Relationship between load imbalance and system utility")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=260, bbox_inches="tight")
    plt.close()


def build_overview_rows(e2e_pair_rows: List[Dict[str, Any]], e2e_pair_summary: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for level in LEVELS:
        level_pairs = [row for row in e2e_pair_rows if row["resource_level"] == level]
        if not level_pairs:
            continue
        rows.append(
            {
                "scope": level,
                "avg_imbalance_reduction_percent": mean([row["imbalance_reduction_percent"] for row in level_pairs]),
                "cara_win_rate": mean([row["cara_lower_imbalance"] for row in level_pairs]),
                "avg_utility_gain_percent": mean([row["utility_gain_percent"] for row in level_pairs]),
            }
        )

    if e2e_pair_rows:
        rows.append(
            {
                "scope": "overall",
                "avg_imbalance_reduction_percent": mean([row["imbalance_reduction_percent"] for row in e2e_pair_rows]),
                "cara_win_rate": mean([row["cara_lower_imbalance"] for row in e2e_pair_rows]),
                "avg_utility_gain_percent": mean([row["utility_gain_percent"] for row in e2e_pair_rows]),
            }
        )

    if e2e_pair_summary:
        best = max(e2e_pair_summary, key=lambda row: row["imbalance_reduction_percent_mean"])
        rows.append(
            {
                "scope": "max_reduction_point",
                "resource_level": best["resource_level"],
                "md_count": best["md_count"],
                "avg_imbalance_reduction_percent": best["imbalance_reduction_percent_mean"],
                "cara_win_rate": best["cara_lower_imbalance_rate"],
                "avg_utility_gain_percent": best.get("utility_gain_percent_mean", 0.0),
            }
        )
    return rows


def build_replay_overview_rows(replay_pair_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for mask_source in ["Baseline-RR", "Baseline-CARA"]:
        mask_pairs = [row for row in replay_pair_rows if row["mask_source"] == mask_source]
        if not mask_pairs:
            continue
        rows.append(
            {
                "mask_source": mask_source,
                "avg_imbalance_reduction_percent": mean([row["imbalance_reduction_percent"] for row in mask_pairs]),
                "cara_win_rate": mean([row["cara_lower_imbalance"] for row in mask_pairs]),
            }
        )
    if replay_pair_rows:
        rows.append(
            {
                "mask_source": "overall",
                "avg_imbalance_reduction_percent": mean([row["imbalance_reduction_percent"] for row in replay_pair_rows]),
                "cara_win_rate": mean([row["cara_lower_imbalance"] for row in replay_pair_rows]),
            }
        )
    return rows


def write_paper_analysis(
    path: Path,
    overview_rows: List[Dict[str, Any]],
    replay_overview_rows: List[Dict[str, Any]],
) -> None:
    overall = next((row for row in overview_rows if row["scope"] == "overall"), None)
    best = next((row for row in overview_rows if row["scope"] == "max_reduction_point"), None)
    level_rows = [row for row in overview_rows if row["scope"] in LEVELS]
    replay_overall = next((row for row in replay_overview_rows if row["mask_source"] == "overall"), None)

    if overall is None:
        return

    level_sentence = "; ".join(
        f"{row['scope']}={row['avg_imbalance_reduction_percent']:.2f}%"
        for row in level_rows
    )
    best_sentence = ""
    if best is not None:
        best_sentence = (
            f" The maximum reduction appears in the {best['resource_level']} resource setting with "
            f"N={int(best['md_count'])}, where the load imbalance index is reduced by "
            f"{best['avg_imbalance_reduction_percent']:.2f}%."
        )

    if overall["avg_imbalance_reduction_percent"] > 0.0:
        conclusion = (
            "These results indicate that the utility improvement of CARA is consistent with its ability "
            "to reduce capacity-normalized load concentration across edge servers."
        )
    else:
        conclusion = (
            "The end-to-end comparison should be interpreted together with the replay study, because the "
            "two methods may select different offloading masks and the final load distribution is affected "
            "by both offloading and assignment decisions."
        )

    replay_sentence = ""
    if replay_overall is not None:
        replay_sentence = (
            f" In the fixed-mask replay study, replacing RR assignment with CARA reduces the load "
            f"imbalance index by {replay_overall['avg_imbalance_reduction_percent']:.2f}% on average "
            f"and wins in {replay_overall['cara_win_rate'] * 100.0:.2f}% of replay cases, which isolates "
            "the contribution of the task-server assignment module itself."
        )

    text = (
        "Experiment 4 evaluates the load-distribution mechanism of CARA by comparing it with "
        "a round-robin task-server assignment baseline under the same offloading search, closed-form "
        "resource allocation, task generation, reliability model, utility function, and reliability "
        "threshold. Across all resource levels and user scales, CARA changes the load imbalance index "
        f"by {overall['avg_imbalance_reduction_percent']:.2f}% on average and obtains a lower load "
        f"imbalance index in {overall['cara_win_rate'] * 100.0:.2f}% of repeated trials. The average "
        f"utility gain is {overall['avg_utility_gain_percent']:.2f}%. By resource level, the average "
        f"load imbalance reductions are {level_sentence}.{best_sentence} {conclusion}{replay_sentence} "
        "Since the closed-form resource allocation splits each server's computing capacity among the "
        "tasks assigned to that server, a more balanced normalized load distribution weakens resource "
        "dilution, reduces offloaded execution delay, and thereby supports higher system utility."
    )
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: load distribution and CARA mechanism validation")
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--particles", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiment4" / "results")
    args = parser.parse_args()

    repeats = max(args.repeats, 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    e2e_rows: List[Dict[str, Any]] = []
    replay_rows: List[Dict[str, Any]] = []

    for level in LEVELS:
        for md_count in MD_COUNTS:
            sc = paper_scenario(md_count, level)
            for repeat in range(repeats):
                seed = 91000 + md_count * 100 + repeat
                tasks, devices, servers = generate_system(sc, seed=seed)

                method_results: Dict[str, Tuple[np.ndarray, Dict[str, Any]]] = {}
                for method_label, method_mode, _, _ in METHODS:
                    offload_bits, solution = run_end_to_end_case(
                        tasks=tasks,
                        devices=devices,
                        servers=servers,
                        sc=sc,
                        seed=seed,
                        method_mode=method_mode,
                        particles=args.particles,
                        iterations=args.iterations,
                    )
                    method_results[method_label] = (offload_bits, solution)

                    row = make_base_row(
                        resource_level=level,
                        md_count=md_count,
                        repeat=repeat,
                        seed=seed,
                        method_label=method_label,
                        method_mode=method_mode,
                        sc=sc,
                        solution=solution,
                    )
                    add_load_columns(row, servers, solution)
                    e2e_rows.append(row)

                for mask_source, (offload_bits, _) in method_results.items():
                    for assignment_label, assignment_mode, _, _ in METHODS:
                        solution = evaluate_solution(
                            tasks=tasks,
                            devices=devices,
                            servers=servers,
                            offload_bits=offload_bits,
                            sc=sc,
                            assignment_mode=assignment_mode,
                        )
                        row = make_base_row(
                            resource_level=level,
                            md_count=md_count,
                            repeat=repeat,
                            seed=seed,
                            method_label=assignment_label,
                            method_mode=assignment_mode,
                            sc=sc,
                            solution=solution,
                        )
                        row["mask_source"] = mask_source
                        row["assignment_method"] = assignment_label
                        add_load_columns(row, servers, solution)
                        replay_rows.append(row)

    e2e_summary = summarize_by_method(e2e_rows, ("resource_level", "md_count", "method"))
    e2e_pair_rows = build_e2e_pair_rows(e2e_rows)
    e2e_pair_summary = summarize_pairs(e2e_pair_rows, ("resource_level", "md_count"))

    replay_summary = summarize_by_method(replay_rows, ("resource_level", "md_count", "mask_source", "assignment_method"))
    replay_pair_rows = build_replay_pair_rows(replay_rows)
    replay_pair_summary = summarize_pairs(replay_pair_rows, ("resource_level", "md_count", "mask_source"))

    overview_rows = build_overview_rows(e2e_pair_rows, e2e_pair_summary)
    replay_overview_rows = build_replay_overview_rows(replay_pair_rows)

    write_csv(args.out_dir / "load_e2e_runs.csv", e2e_rows)
    write_csv(args.out_dir / "load_e2e_summary.csv", e2e_summary)
    write_csv(args.out_dir / "load_e2e_pair_runs.csv", e2e_pair_rows)
    write_csv(args.out_dir / "load_e2e_pair_summary.csv", e2e_pair_summary)
    write_csv(args.out_dir / "load_replay_runs.csv", replay_rows)
    write_csv(args.out_dir / "load_replay_summary.csv", replay_summary)
    write_csv(args.out_dir / "load_replay_pair_runs.csv", replay_pair_rows)
    write_csv(args.out_dir / "load_replay_pair_summary.csv", replay_pair_summary)
    write_csv(args.out_dir / "load_replay_overview.csv", replay_overview_rows)
    write_csv(args.out_dir / "load_result_overview.csv", overview_rows)

    plot_load_imbalance(e2e_summary, args.out_dir / "load_imbalance_vs_user_scale.png")
    plot_representative_load_distribution(e2e_rows, args.out_dir / "normalized_load_distribution_medium_n80.png")
    plot_imbalance_utility_scatter(e2e_rows, args.out_dir / "load_imbalance_utility_scatter.png")
    write_paper_analysis(args.out_dir / "paper_experiment4_analysis.md", overview_rows, replay_overview_rows)

    print(f"saved: {args.out_dir / 'load_e2e_runs.csv'}")
    print(f"saved: {args.out_dir / 'load_e2e_summary.csv'}")
    print(f"saved: {args.out_dir / 'load_e2e_pair_summary.csv'}")
    print(f"saved: {args.out_dir / 'load_replay_runs.csv'}")
    print(f"saved: {args.out_dir / 'load_replay_pair_summary.csv'}")
    print(f"saved: {args.out_dir / 'load_replay_overview.csv'}")
    print(f"saved: {args.out_dir / 'load_result_overview.csv'}")
    print(f"saved: {args.out_dir / 'load_imbalance_vs_user_scale.png'}")
    print(f"saved: {args.out_dir / 'normalized_load_distribution_medium_n80.png'}")
    print(f"saved: {args.out_dir / 'load_imbalance_utility_scatter.png'}")
    print(f"saved: {args.out_dir / 'paper_experiment4_analysis.md'}")


if __name__ == "__main__":
    main()
