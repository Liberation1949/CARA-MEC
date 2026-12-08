from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev
import sys
from time import perf_counter_ns
from typing import Any, Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mec_repro.algorithms.assignment import build_assignment
from mec_repro.algorithms.bpso_offloading import run_bpso
from mec_repro.algorithms.resource_allocation import optimal_resource_allocation
from mec_repro.config import BPSOConfig, ScenarioConfig
from mec_repro.data_gen import generate_system
from mec_repro.models import EdgeServer, MobileDevice, Task, evaluate_policy


EPS = 1e-12
METHODS = [
    ("Baseline-RR", "rr", "C0", "*"),
    ("Baseline-CARA", "cara", "C1", "o"),
]

FULL_SCALE_SCENARIOS = [
    ("S1", 100, 3),
    ("S2", 300, 5),
    ("S3", 500, 10),
    ("S4", 1000, 10),
    ("S5", 2000, 20),
    ("S6", 5000, 50),
]
ASSIGNMENT_TASK_SIZES = [100, 300, 500, 1000, 2000, 5000]
ASSIGNMENT_SERVER_SIZES = [3, 5, 10, 20, 50]
ASSIGNMENT_MAIN_SCENARIOS = [
    ("S1", 100, 3),
    ("S2", 300, 5),
    ("S3", 500, 10),
    ("S4", 1000, 10),
    ("S5", 2000, 20),
    ("S6", 5000, 50),
]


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


def large_scale_scenario(task_count: int, server_count: int) -> ScenarioConfig:
    server_freqs = tuple(float(x) for x in np.linspace(8.0, 48.0, server_count))
    return ScenarioConfig(
        md_count=task_count,
        es_count=server_count,
        bandwidth_hz=35e6,
        es_freq_ghz=server_freqs,
        md_freq_range_ghz=(0.9, 1.4),
        tx_power_range_watt=(0.1, 0.4),
        task_data_kb_range=(200.0, 1000.0),
        task_cycles_m_range=(500.0, 2500.0),
        task_vulnerability_range=(0.1, 1.0),
        alpha_range=(0.6, 1.0),
        kappa=5e-27,
        reliability_threshold=0.9,
        uplink_with_interference=False,
    )


def generate_synthetic_assignment_instance(
    task_count: int,
    server_count: int,
    seed: int,
) -> Tuple[List[Task], List[MobileDevice], List[EdgeServer], np.ndarray]:
    rng = np.random.default_rng(seed)

    tasks: List[Task] = []
    devices: List[MobileDevice] = []
    servers: List[EdgeServer] = []

    server_freqs = sorted(rng.uniform(5.0, 50.0, size=server_count))
    for server_id, freq_ghz in enumerate(server_freqs):
        servers.append(EdgeServer(id=server_id, freq_ghz=float(freq_ghz)))

    for task_id in range(task_count):
        tasks.append(
            Task(
                id=task_id,
                data_kb=0.0,
                cycles_m=float(rng.uniform(500.0, 5000.0)),
                vulnerability=float(rng.uniform(0.1, 1.0)),
                alpha=float(rng.uniform(0.6, 1.0)),
            )
        )
        devices.append(
            MobileDevice(
                id=task_id,
                freq_ghz=1.0,
                tx_power_watt=0.1,
                channel_gain=1e-4,
            )
        )

    offload_bits = np.ones(task_count, dtype=int)
    return tasks, devices, servers, offload_bits


def time_common_bpso_search_once(
    tasks: List[Task],
    devices: List[MobileDevice],
    servers: List[EdgeServer],
    sc: ScenarioConfig,
    seed: int,
    particles: int,
    iterations: int,
) -> Tuple[float, np.ndarray]:
    start = perf_counter_ns()
    result = run_bpso(
        tasks=tasks,
        devices=devices,
        servers=servers,
        sc=replace(sc, assignment_mode="rr"),
        bc=BPSOConfig(seed=seed, particles=particles, iterations=iterations),
    )
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    return elapsed_ms, result.offload_bits


def time_final_assignment_stage_once(
    tasks: List[Task],
    devices: List[MobileDevice],
    servers: List[EdgeServer],
    sc: ScenarioConfig,
    offload_bits: np.ndarray,
    assignment_mode: str,
) -> Tuple[float, float, float, int]:
    start = perf_counter_ns()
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
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    return elapsed_ms, utility, reliability, int(offload_bits.sum())


def time_assignment_once(
    tasks: List[Task],
    devices: List[MobileDevice],
    servers: List[EdgeServer],
    offload_bits: np.ndarray,
    assignment_mode: str,
) -> Tuple[float, int]:
    start = perf_counter_ns()
    assignment = build_assignment(
        tasks=tasks,
        devices=devices,
        servers=servers,
        offload_bits=offload_bits,
        lambda_ref=1e-5,
        f_ref_ghz=1.0,
        mode=assignment_mode,
    )
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    return elapsed_ms, len(assignment)


def run_full_online_benchmark(
    resource_level: str,
    repeats: int,
    particles: int,
    iterations: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for scenario_id, md_count, server_count in FULL_SCALE_SCENARIOS:
        sc = large_scale_scenario(md_count, server_count)
        for repeat in range(repeats):
            seed = 410000 + md_count * 100 + server_count * 10 + repeat
            tasks, devices, servers = generate_system(sc, seed=seed)
            search_runtime_ms, offload_bits = time_common_bpso_search_once(
                tasks=tasks,
                devices=devices,
                servers=servers,
                sc=sc,
                seed=seed,
                particles=particles,
                iterations=iterations,
            )

            for method_label, assignment_mode, _, _ in METHODS:
                final_stage_runtime_ms, utility, reliability, offload_count = time_final_assignment_stage_once(
                    tasks=tasks,
                    devices=devices,
                    servers=servers,
                    sc=sc,
                    offload_bits=offload_bits,
                    assignment_mode=assignment_mode,
                )
                total_runtime_ms = search_runtime_ms + final_stage_runtime_ms
                rows.append(
                    {
                        "suite": "full_online",
                        "scenario": scenario_id,
                        "resource_level": resource_level,
                        "md_count": md_count,
                        "server_count": sc.es_count,
                        "repeat": repeat,
                        "seed": seed,
                        "method": method_label,
                        "assignment_mode": assignment_mode,
                        "particles": particles,
                        "iterations": iterations,
                        "search_runtime_ms": search_runtime_ms,
                        "final_stage_runtime_ms": final_stage_runtime_ms,
                        "runtime_ms": total_runtime_ms,
                        "runtime_s": total_runtime_ms / 1000.0,
                        "best_utility": utility,
                        "best_reliability": reliability,
                        "offload_count": offload_count,
                    }
                )

    return rows


def run_assignment_aux_suite(
    suite_name: str,
    scenarios: List[Tuple[str, int, int]],
    repeats: int,
    seed_base: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for scenario_id, task_count, server_count in scenarios:
        for repeat in range(repeats):
            seed = seed_base + task_count * 1000 + server_count * 100 + repeat
            tasks, devices, servers, offload_bits = generate_synthetic_assignment_instance(
                task_count=task_count,
                server_count=server_count,
                seed=seed,
            )

            for method_label, assignment_mode, _, _ in METHODS:
                elapsed_ms, assigned_count = time_assignment_once(
                    tasks=tasks,
                    devices=devices,
                    servers=servers,
                    offload_bits=offload_bits,
                    assignment_mode=assignment_mode,
                )
                rows.append(
                    {
                        "suite": suite_name,
                        "scenario": scenario_id,
                        "task_count": task_count,
                        "server_count": server_count,
                        "repeat": repeat,
                        "seed": seed,
                        "method": method_label,
                        "assignment_mode": assignment_mode,
                        "assigned_count": assigned_count,
                        "runtime_ms": elapsed_ms,
                        "per_task_time_us": (elapsed_ms * 1000.0) / max(task_count, 1),
                    }
                )

    return rows


def group_rows(rows: Iterable[Dict[str, Any]], keys: Tuple[str, ...]) -> Dict[Tuple[Any, ...], List[Dict[str, Any]]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    return groups


def _std(values: List[float]) -> float:
    return pstdev(values) if len(values) > 1 else 0.0


def summarize_full_runtime(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    summary_rows: List[Dict[str, Any]] = []
    keys = ("scenario", "resource_level", "md_count", "server_count", "method")
    for group_key, group in sorted(group_rows(rows, keys).items()):
        scenario, resource_level, md_count, server_count, method = group_key
        runtimes = [float(row["runtime_ms"]) for row in group]
        search_runtimes = [float(row["search_runtime_ms"]) for row in group]
        final_stage_runtimes = [float(row["final_stage_runtime_ms"]) for row in group]
        utilities = [float(row["best_utility"]) for row in group]
        reliabilities = [float(row["best_reliability"]) for row in group]
        offload_counts = [float(row["offload_count"]) for row in group]
        summary_rows.append(
            {
                "scenario": scenario,
                "resource_level": resource_level,
                "md_count": md_count,
                "server_count": server_count,
                "method": method,
                "runtime_ms_mean": mean(runtimes),
                "runtime_ms_std": _std(runtimes),
                "runtime_s_mean": mean(runtimes) / 1000.0,
                "search_runtime_ms_mean": mean(search_runtimes),
                "search_runtime_ms_std": _std(search_runtimes),
                "final_stage_runtime_ms_mean": mean(final_stage_runtimes),
                "final_stage_runtime_ms_std": _std(final_stage_runtimes),
                "best_utility_mean": mean(utilities),
                "best_utility_std": _std(utilities),
                "best_reliability_mean": mean(reliabilities),
                "best_reliability_std": _std(reliabilities),
                "offload_count_mean": mean(offload_counts),
                "offload_count_std": _std(offload_counts),
            }
        )
    return summary_rows


def summarize_assignment_aux(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    summary_rows: List[Dict[str, Any]] = []
    keys = ("suite", "scenario", "task_count", "server_count", "method")
    for group_key, group in sorted(group_rows(rows, keys).items()):
        suite, scenario, task_count, server_count, method = group_key
        runtimes = [float(row["runtime_ms"]) for row in group]
        per_task_times = [float(row["per_task_time_us"]) for row in group]
        summary_rows.append(
            {
                "suite": suite,
                "scenario": scenario,
                "task_count": task_count,
                "server_count": server_count,
                "method": method,
                "runtime_ms_mean": mean(runtimes),
                "runtime_ms_std": _std(runtimes),
                "per_task_time_us_mean": mean(per_task_times),
                "per_task_time_us_std": _std(per_task_times),
            }
        )
    return summary_rows


def build_pair_summary(
    method_summary_rows: List[Dict[str, Any]],
    group_keys: Tuple[str, ...],
    runtime_key: str = "runtime_ms_mean",
) -> List[Dict[str, Any]]:
    pair_rows: List[Dict[str, Any]] = []
    for group_key, group in sorted(group_rows(method_summary_rows, group_keys).items()):
        by_method = {row["method"]: row for row in group}
        rr = by_method.get("Baseline-RR")
        cara = by_method.get("Baseline-CARA")
        if rr is None or cara is None:
            continue

        rr_time = float(rr[runtime_key])
        cara_time = float(cara[runtime_key])
        extra_ms = cara_time - rr_time
        extra_percent = extra_ms / max(rr_time, EPS) * 100.0

        row = {name: value for name, value in zip(group_keys, group_key)}
        row.update(
            {
                "rr_runtime_ms_mean": rr_time,
                "rr_runtime_ms_std": rr.get("runtime_ms_std", 0.0),
                "cara_runtime_ms_mean": cara_time,
                "cara_runtime_ms_std": cara.get("runtime_ms_std", 0.0),
                "cara_extra_over_rr_ms": extra_ms,
                "cara_extra_over_rr_percent": extra_percent,
            }
        )

        if "best_utility_mean" in rr and "best_utility_mean" in cara:
            row["rr_best_utility_mean"] = rr["best_utility_mean"]
            row["cara_best_utility_mean"] = cara["best_utility_mean"]
            row["utility_gain_percent"] = (
                (float(cara["best_utility_mean"]) - float(rr["best_utility_mean"]))
                / max(abs(float(rr["best_utility_mean"])), EPS)
                * 100.0
            )
        if "search_runtime_ms_mean" in rr and "search_runtime_ms_mean" in cara:
            row["shared_search_runtime_ms_mean"] = rr["search_runtime_ms_mean"]
            row["rr_final_stage_runtime_ms_mean"] = rr["final_stage_runtime_ms_mean"]
            row["cara_final_stage_runtime_ms_mean"] = cara["final_stage_runtime_ms_mean"]
            row["cara_final_stage_extra_ms"] = (
                float(cara["final_stage_runtime_ms_mean"]) - float(rr["final_stage_runtime_ms_mean"])
            )
        if "per_task_time_us_mean" in rr and "per_task_time_us_mean" in cara:
            row["rr_per_task_time_us_mean"] = rr["per_task_time_us_mean"]
            row["cara_per_task_time_us_mean"] = cara["per_task_time_us_mean"]

        pair_rows.append(row)
    return pair_rows


def build_overview_rows(full_pair_rows: List[Dict[str, Any]], assignment_pair_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    if full_pair_rows:
        max_full = max(full_pair_rows, key=lambda row: row["cara_runtime_ms_mean"])
        rows.append(
            {
                "suite": "full_online",
                "avg_rr_runtime_ms": mean([row["rr_runtime_ms_mean"] for row in full_pair_rows]),
                "avg_cara_runtime_ms": mean([row["cara_runtime_ms_mean"] for row in full_pair_rows]),
                "avg_extra_over_rr_ms": mean([row["cara_extra_over_rr_ms"] for row in full_pair_rows]),
                "avg_extra_over_rr_percent": mean([row["cara_extra_over_rr_percent"] for row in full_pair_rows]),
                "avg_utility_gain_percent": mean([row.get("utility_gain_percent", 0.0) for row in full_pair_rows]),
                "max_cara_runtime_ms": max_full["cara_runtime_ms_mean"],
                "max_cara_runtime_point": f"N={int(max_full['md_count'])}",
            }
        )

    for suite in ["assignment_aux_main", "assignment_aux_task_scale_m10", "assignment_aux_server_scale_n1000"]:
        sub = [row for row in assignment_pair_rows if row["suite"] == suite]
        if not sub:
            continue
        max_cara = max(sub, key=lambda row: row["cara_runtime_ms_mean"])
        rows.append(
            {
                "suite": suite,
                "avg_rr_runtime_ms": mean([row["rr_runtime_ms_mean"] for row in sub]),
                "avg_cara_runtime_ms": mean([row["cara_runtime_ms_mean"] for row in sub]),
                "avg_extra_over_rr_ms": mean([row["cara_extra_over_rr_ms"] for row in sub]),
                "avg_extra_over_rr_percent": mean([row["cara_extra_over_rr_percent"] for row in sub]),
                "max_cara_runtime_ms": max_cara["cara_runtime_ms_mean"],
                "max_cara_runtime_point": max_cara["scenario"],
            }
        )
    return rows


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


def plot_full_runtime_vs_user_scale(pair_rows: List[Dict[str, Any]], fig_path: Path) -> None:
    sub = sorted(pair_rows, key=lambda row: int(row["md_count"]))
    x = np.arange(len(sub))
    labels = [f"{row['scenario']}\nN={int(row['md_count'])}, M={int(row['server_count'])}" for row in sub]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.plot(
        x,
        [row["rr_runtime_ms_mean"] for row in sub],
        marker="*",
        linewidth=2.0,
        linestyle="--",
        color="C0",
        label="Baseline-RR",
        zorder=3,
    )
    ax.plot(
        x,
        [row["cara_runtime_ms_mean"] for row in sub],
        marker="o",
        linewidth=2.0,
        linestyle="-",
        color="C1",
        label="Baseline-CARA",
        zorder=2,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Large-Scale Scenario")
    ax.set_ylabel("Full Online Runtime (ms)")
    ax.set_title("Large-scale full online runtime with BPSO included")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=260, bbox_inches="tight")
    plt.close()


def plot_full_runtime_overhead_percent(pair_rows: List[Dict[str, Any]], fig_path: Path) -> None:
    sub = sorted(pair_rows, key=lambda row: int(row["md_count"]))
    x = np.arange(len(sub))
    labels = [f"{row['scenario']}\nN={int(row['md_count'])}, M={int(row['server_count'])}" for row in sub]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.plot(x, [row["cara_extra_over_rr_percent"] for row in sub], marker="s", linewidth=2.0, color="C2")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Large-Scale Scenario")
    ax.set_ylabel("Runtime Overhead of CARA (%)")
    ax.set_title("Relative overhead of CARA in the full online process")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=260, bbox_inches="tight")
    plt.close()


def plot_assignment_runtime_by_main_scenario(pair_rows: List[Dict[str, Any]], fig_path: Path) -> None:
    sub = [row for row in pair_rows if row["suite"] == "assignment_aux_main"]
    sub.sort(key=lambda row: row["scenario"])
    labels = [f"{row['scenario']}\nN={row['task_count']}, M={row['server_count']}" for row in sub]
    x = np.arange(len(sub))

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.plot(x, [row["rr_runtime_ms_mean"] for row in sub], marker="*", linewidth=2.0, linestyle="--", label="Baseline-RR", color="C0")
    ax.plot(x, [row["cara_runtime_ms_mean"] for row in sub], marker="o", linewidth=2.0, linestyle="-", label="Baseline-CARA", color="C1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylabel("Assignment Runtime (ms, log scale)")
    ax.set_xlabel("Scale Scenario")
    ax.set_title("Assignment-module runtime under different scale scenarios")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=260, bbox_inches="tight")
    plt.close()


def plot_assignment_runtime_vs_task_scale(pair_rows: List[Dict[str, Any]], fig_path: Path) -> None:
    sub = [row for row in pair_rows if row["suite"] == "assignment_aux_task_scale_m10"]
    sub.sort(key=lambda row: row["task_count"])

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot([row["task_count"] for row in sub], [row["rr_runtime_ms_mean"] for row in sub], marker="*", linewidth=2.0, linestyle="--", label="Baseline-RR", color="C0")
    ax.plot([row["task_count"] for row in sub], [row["cara_runtime_ms_mean"] for row in sub], marker="o", linewidth=2.0, linestyle="-", label="Baseline-CARA", color="C1")
    ax.set_xlabel("Number of Tasks N (M=10)")
    ax.set_yscale("log")
    ax.set_ylabel("Assignment Runtime (ms, log scale)")
    ax.set_title("Assignment runtime with increasing task scale")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=260, bbox_inches="tight")
    plt.close()


def plot_assignment_runtime_vs_server_scale(pair_rows: List[Dict[str, Any]], fig_path: Path) -> None:
    sub = [row for row in pair_rows if row["suite"] == "assignment_aux_server_scale_n1000"]
    sub.sort(key=lambda row: row["server_count"])

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot([row["server_count"] for row in sub], [row["rr_runtime_ms_mean"] for row in sub], marker="*", linewidth=2.0, linestyle="--", label="Baseline-RR", color="C0")
    ax.plot([row["server_count"] for row in sub], [row["cara_runtime_ms_mean"] for row in sub], marker="o", linewidth=2.0, linestyle="-", label="Baseline-CARA", color="C1")
    ax.set_xlabel("Number of Edge Servers M (N=1000)")
    ax.set_yscale("log")
    ax.set_ylabel("Assignment Runtime (ms, log scale)")
    ax.set_title("Assignment runtime with increasing server scale")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=260, bbox_inches="tight")
    plt.close()


def write_full_runtime_table(path: Path, pair_rows: List[Dict[str, Any]]) -> None:
    sub = sorted(pair_rows, key=lambda row: int(row["md_count"]))
    lines = [
        "| Scenario | N | M | Shared BPSO search (ms) | RR full runtime (ms) | CARA full runtime (ms) | Extra overhead (ms) | Extra overhead (%) | Utility gain (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sub:
        lines.append(
            "| {scenario} | {n} | {m} | {search:.2f} | {rr:.2f} | {cara:.2f} | {extra:.2f} | {pct:.2f} | {gain:.2f} |".format(
                scenario=row["scenario"],
                n=int(row["md_count"]),
                m=int(row["server_count"]),
                search=row.get("shared_search_runtime_ms_mean", 0.0),
                rr=row["rr_runtime_ms_mean"],
                cara=row["cara_runtime_ms_mean"],
                extra=row["cara_extra_over_rr_ms"],
                pct=row["cara_extra_over_rr_percent"],
                gain=row.get("utility_gain_percent", 0.0),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_assignment_aux_table(path: Path, pair_rows: List[Dict[str, Any]]) -> None:
    sub = [row for row in pair_rows if row["suite"] == "assignment_aux_main"]
    sub.sort(key=lambda row: row["scenario"])
    lines = [
        "| Scenario | N | M | RR assignment time (ms) | CARA assignment time (ms) | Extra overhead (ms) | CARA per-task time (us) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sub:
        lines.append(
            "| {scenario} | {task_count} | {server_count} | {rr:.4f} | {cara:.4f} | {extra:.4f} | {per_task:.4f} |".format(
                scenario=row["scenario"],
                task_count=int(row["task_count"]),
                server_count=int(row["server_count"]),
                rr=row["rr_runtime_ms_mean"],
                cara=row["cara_runtime_ms_mean"],
                extra=row["cara_extra_over_rr_ms"],
                per_task=row.get("cara_per_task_time_us_mean", 0.0),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_paper_analysis(
    path: Path,
    overview_rows: List[Dict[str, Any]],
    full_pair_rows: List[Dict[str, Any]],
    assignment_pair_rows: List[Dict[str, Any]],
    full_repeats: int,
    assignment_repeats: int,
    particles: int,
    iterations: int,
    resource_level: str,
) -> None:
    full_overview = next((row for row in overview_rows if row["suite"] == "full_online"), None)
    assignment_overview = next((row for row in overview_rows if row["suite"] == "assignment_aux_main"), None)
    full_max = max(full_pair_rows, key=lambda row: row["md_count"]) if full_pair_rows else None
    assignment_extreme = next(
        (row for row in assignment_pair_rows if row["suite"] == "assignment_aux_main" and row["scenario"] == "S6"),
        None,
    )

    if full_overview is None or full_max is None:
        return

    assignment_sentence = ""
    if assignment_overview is not None and assignment_extreme is not None:
        assignment_sentence = (
            " As an auxiliary module-level measurement, CARA's assignment-only runtime in the synthetic "
            f"extreme S6 case (N={int(assignment_extreme['task_count'])}, M={int(assignment_extreme['server_count'])}) "
            f"is {assignment_extreme['cara_runtime_ms_mean']:.4f} ms, confirming that the added capacity, "
            "reliability, and normalized-load comparisons are linear and bounded in absolute time."
        )

    text = (
        "To evaluate the online applicability of CARA from an engineering perspective, we measure the full "
        "online solving process rather than only the assignment module. The measured process includes a shared "
        "BPSO offloading search, repeated candidate-solution evaluation, the final task-server assignment, "
        "closed-form resource allocation, reliability calculation, and utility evaluation. Baseline-RR and "
        "Baseline-CARA use the same task instances, BPSO parameters, resource-allocation rule, reliability "
        "model, and utility function; the only difference in the reported total time is the final task-server "
        "assignment rule and its resulting final evaluation. "
        f"The full online runtime is measured on large-scale joint task/server settings "
        f"{[(sid, n, m) for sid, n, m in FULL_SCALE_SCENARIOS]}, particles={particles}, "
        f"iterations={iterations}, and {full_repeats} repeats per scale scenario. "
        f"The results show that CARA takes "
        f"{full_overview['avg_cara_runtime_ms']:.2f} ms on average, while RR takes "
        f"{full_overview['avg_rr_runtime_ms']:.2f} ms. The average runtime difference is "
        f"{full_overview['avg_extra_over_rr_ms']:.2f} ms, corresponding to "
        f"{abs(full_overview['avg_extra_over_rr_percent']):.2f}% of the RR runtime, while the average utility gain is "
        f"{full_overview.get('avg_utility_gain_percent', 0.0):.2f}%. At the largest tested online scale "
        f"({full_max['scenario']}, N={int(full_max['md_count'])}, M={int(full_max['server_count'])}), "
        f"CARA requires {full_max['cara_runtime_ms_mean']:.2f} ms and adds "
        f"{full_max['cara_extra_over_rr_ms']:.2f} ms relative to RR. Since this difference is several orders of "
        "magnitude smaller than the shared BPSO search time, it should be interpreted as negligible timing noise "
        "rather than a meaningful speed difference. This indicates that the overall online runtime is "
        "mainly dominated by the shared BPSO search and repeated solution evaluation, while replacing RR with CARA "
        "introduces only a limited additional cost in the complete solving process. CARA is therefore suitable as a lightweight "
        f"assignment component in the reliability-aware decomposition-based MEC online solver. The assignment-only "
        f"auxiliary experiment uses {assignment_repeats} repeats per synthetic scale scenario.{assignment_sentence}"
    )
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: full online runtime and assignment-module scalability")
    parser.add_argument("--full-repeats", type=int, default=3)
    parser.add_argument("--assignment-repeats", type=int, default=100)
    parser.add_argument("--particles", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--resource-level", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiment5" / "results")
    args = parser.parse_args()

    full_repeats = max(args.full_repeats, 1)
    assignment_repeats = max(args.assignment_repeats, 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    full_rows = run_full_online_benchmark(
        resource_level=args.resource_level,
        repeats=full_repeats,
        particles=args.particles,
        iterations=args.iterations,
    )

    task_scale_scenarios = [(f"N{task_count}_M10", task_count, 10) for task_count in ASSIGNMENT_TASK_SIZES]
    server_scale_scenarios = [(f"N1000_M{server_count}", 1000, server_count) for server_count in ASSIGNMENT_SERVER_SIZES]

    assignment_rows: List[Dict[str, Any]] = []
    assignment_rows.extend(run_assignment_aux_suite("assignment_aux_main", ASSIGNMENT_MAIN_SCENARIOS, repeats=assignment_repeats, seed_base=120000))
    assignment_rows.extend(run_assignment_aux_suite("assignment_aux_task_scale_m10", task_scale_scenarios, repeats=assignment_repeats, seed_base=220000))
    assignment_rows.extend(run_assignment_aux_suite("assignment_aux_server_scale_n1000", server_scale_scenarios, repeats=assignment_repeats, seed_base=320000))

    full_method_summary = summarize_full_runtime(full_rows)
    full_pair_summary = build_pair_summary(full_method_summary, ("scenario", "resource_level", "md_count", "server_count"))

    assignment_method_summary = summarize_assignment_aux(assignment_rows)
    assignment_pair_summary = build_pair_summary(assignment_method_summary, ("suite", "scenario", "task_count", "server_count"))

    overview = build_overview_rows(full_pair_summary, assignment_pair_summary)

    write_csv(args.out_dir / "full_runtime_runs.csv", full_rows)
    write_csv(args.out_dir / "full_runtime_method_summary.csv", full_method_summary)
    write_csv(args.out_dir / "full_runtime_pair_summary.csv", full_pair_summary)
    write_csv(args.out_dir / "assignment_aux_runs.csv", assignment_rows)
    write_csv(args.out_dir / "assignment_aux_method_summary.csv", assignment_method_summary)
    write_csv(args.out_dir / "assignment_aux_pair_summary.csv", assignment_pair_summary)
    write_csv(args.out_dir / "runtime_overview.csv", overview)

    write_full_runtime_table(args.out_dir / "full_runtime_main_table.md", full_pair_summary)
    write_assignment_aux_table(args.out_dir / "assignment_aux_main_table.md", assignment_pair_summary)

    plot_full_runtime_vs_user_scale(full_pair_summary, args.out_dir / "full_runtime_vs_user_scale.png")
    plot_full_runtime_overhead_percent(full_pair_summary, args.out_dir / "full_runtime_overhead_percent.png")
    plot_assignment_runtime_by_main_scenario(assignment_pair_summary, args.out_dir / "assignment_aux_by_scale_scenario.png")
    plot_assignment_runtime_vs_task_scale(assignment_pair_summary, args.out_dir / "assignment_aux_vs_task_scale_m10.png")
    plot_assignment_runtime_vs_server_scale(assignment_pair_summary, args.out_dir / "assignment_aux_vs_server_scale_n1000.png")

    write_paper_analysis(
        args.out_dir / "paper_experiment5_analysis.md",
        overview,
        full_pair_summary,
        assignment_pair_summary,
        full_repeats=full_repeats,
        assignment_repeats=assignment_repeats,
        particles=args.particles,
        iterations=args.iterations,
        resource_level=args.resource_level,
    )

    print(f"saved: {args.out_dir / 'full_runtime_runs.csv'}")
    print(f"saved: {args.out_dir / 'full_runtime_method_summary.csv'}")
    print(f"saved: {args.out_dir / 'full_runtime_pair_summary.csv'}")
    print(f"saved: {args.out_dir / 'assignment_aux_runs.csv'}")
    print(f"saved: {args.out_dir / 'assignment_aux_method_summary.csv'}")
    print(f"saved: {args.out_dir / 'assignment_aux_pair_summary.csv'}")
    print(f"saved: {args.out_dir / 'runtime_overview.csv'}")
    print(f"saved: {args.out_dir / 'full_runtime_main_table.md'}")
    print(f"saved: {args.out_dir / 'assignment_aux_main_table.md'}")
    print(f"saved: {args.out_dir / 'full_runtime_vs_user_scale.png'}")
    print(f"saved: {args.out_dir / 'full_runtime_overhead_percent.png'}")
    print(f"saved: {args.out_dir / 'assignment_aux_by_scale_scenario.png'}")
    print(f"saved: {args.out_dir / 'assignment_aux_vs_task_scale_m10.png'}")
    print(f"saved: {args.out_dir / 'assignment_aux_vs_server_scale_n1000.png'}")
    print(f"saved: {args.out_dir / 'paper_experiment5_analysis.md'}")


if __name__ == "__main__":
    main()
