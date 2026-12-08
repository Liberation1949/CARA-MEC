# CARA-MEC: Capacity-Aware Task Assignment for Reliability-Aware Multi-User Mobile Edge Computing

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](requirements.txt)

Official code and archived experimental artifacts for the **ICIC 2026** paper:

> **Capacity-Aware Task Assignment for Reliability-Aware Multi-User Mobile Edge Computing**  
> Sihan Xia, Yijun Liu, Jing Wu\*, and Wei Hu  
> College of Computer Science and Technology, Wuhan University of Science and Technology, Wuhan, China  
> Hubei Key Laboratory of Intelligent Information Processing and Real-Time Industrial Systems, Wuhan, China  
> (\*Corresponding author: `wujingecs@wust.edu.cn`)

本仓库为 ICIC 2026 录用论文 **《Capacity-Aware Task Assignment for Reliability-Aware Multi-User Mobile Edge Computing》** 的整理发布版本，包含核心算法与仿真模块 `mec_repro`、全部 5 组论文实验的复现与重绘脚本、自检冒烟测试 `scripts/smoke_test.py`，以及已归档的实验 CSV 数值结果与论文图表。

---

## Overview

In reliability-aware multi-user mobile edge computing (MU-MEC), decomposition-based frameworks optimize offloading decisions, task–server assignment, and computing resource allocation sequentially:

1. **Outer Offloading Search (`mec_repro/algorithms/bpso_offloading.py`)**: Binary Particle Swarm Optimization (BPSO) searches the offloading decision vector while penalizing candidates whose system reliability falls below the threshold $R_{\text{th}}$.
2. **Middle Task–Server Assignment (`mec_repro/algorithms/assignment.py`)**: Replaces capacity-agnostic round-robin assignment with capacity-aware, reliability-aware assignment to suppress server load concentration and resource dilution.
3. **Inner Closed-Form Resource Allocation (`mec_repro/algorithms/resource_allocation.py`)**: Analytically allocates each server's computing capacity among assigned tasks to maximize QoE-oriented offloading utility.

---

## Repository Structure

```text
CARA-MEC/
├── README.md
├── LICENSE
├── CITATION.cff
├── MANIFEST.sha256
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── .gitattributes
├── mec_repro/
│   ├── __init__.py
│   ├── config.py                     # ScenarioConfig and BPSOConfig
│   ├── data_gen.py                   # Synthetic MU-MEC task/device/server generator
│   ├── models.py                     # Latency, energy, reliability, and utility models
│   ├── plotting_style.py             # Shared matplotlib styling constants
│   ├── algorithms/
│   │   ├── __init__.py
│   │   ├── assignment.py             # Task-server assignment modes (original/rr/cara/ruad)
│   │   ├── baselines.py              # FOA, RA, JTORA surrogate, NFA, and method wrappers
│   │   ├── bpso_offloading.py        # V-shaped BPSO offloading search
│   │   └── resource_allocation.py    # Closed-form optimal computing allocation
│   └── metrics/
│       ├── __init__.py
│       └── load_balance.py           # Raw load, normalized load, and imbalance index I_L
├── scripts/
│   ├── smoke_test.py                 # Fast end-to-end verification (< 10s)
│   ├── run_experiment1_user_scale.py
│   ├── run_experiment2_input_data.py
│   ├── run_experiment3_workload.py
│   ├── run_experiment4_load_distribution.py
│   ├── run_experiment5_runtime_scalability.py
│   ├── redraw_experiment1.py
│   ├── redraw_experiment2.py
│   └── redraw_experiment3.py
└── experiment1/ .. experiment5/
    ├── README.md
    └── results/                      # Archived CSVs, PNG figures, and summary tables
```

---

## Implementation Notes

`mec_repro/algorithms/assignment.py` dispatches four assignment modes through `build_assignment(..., mode=...)`:

- `"original"` (`reliability_aware_assignment`): sorts tasks and servers by vulnerability index and assigns via round-robin.
- `"rr"` (`round_robin_assignment`): deterministic index-order round-robin across servers (`Baseline-RR`).
- `"cara"` (`capacity_aware_reliability_assignment`): greedy server selection minimizing projected normalized-load imbalance plus a reliability-cost term (`Baseline-CARA`), used in Experiments 4 and 5.
- `"ruad"` (`reliability_utility_aware_assignment_deterministic`): capacity-reliability quota and normalized-load assignment with refinement passes, invoked via `run_modified_method` in Experiments 1–3.

---

## Quick Start

### 1. Environment Setup

Python 3.9+ with `numpy` and `matplotlib`:

```bash
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e .
```

### 2. Smoke Test (< 10s)

Run the self-contained smoke test to verify core APIs, deterministic seeding, load-balance sanity, figure redrawing into a temporary directory, all script `--help` entry points, and a small-grid Experiment 4 run:

```bash
python scripts/smoke_test.py
```

To also run 1-repeat executions of Experiments 1–3 and a reduced Experiment 5 run into a temporary directory:

```bash
python scripts/smoke_test.py --full-smoke
```

---

## Claim-to-Artifact Reproduction Map

All scripts default to writing outputs into their respective `experiment*/results/` directories. Pass `--out-dir <path>` to write to a separate folder without overwriting archived reference outputs.

| Paper Section / Figure | Experiment | Script Entry Point | Archived Outputs | Headline Result in Archived Artifacts |
|---|---|---|---|---|
| Sec. 5.2, Fig. 1 | Exp. 1: User scale ($N \in \{20,35,50,65,80\}$) | `python scripts/run_experiment1_user_scale.py` | [`experiment1/results/`](experiment1/results) (`paper_strict_utility_avg.csv`, `.png`) | Avg utility gain **+6.624%** vs. Original (low +8.216%, med +6.414%, high +5.243%) |
| Sec. 5.2 | Exp. 2: Input data size ($200\text{--}1000\text{ KB}$) | `python scripts/run_experiment2_input_data.py` | [`experiment2/results/`](experiment2/results) (`paper_experiment2_input_data.csv`, `.png`) | Avg utility gain **+6.674%** vs. Original (low +7.695%, med +6.733%, high +5.595%) |
| Sec. 5.3, Fig. 2 | Exp. 3: Task workload ($500\text{--}2500\text{ Mcycles}$) | `python scripts/run_experiment3_workload.py` | [`experiment3/results/`](experiment3/results) (`paper_experiment3_workload.csv`, `.png`) | Advantage over strongest heuristic: **0.5970** avg (min 0.3795, max 0.8310) |
| Sec. 5.4, Fig. 3 | Exp. 4: Load distribution & fixed-mask replay | `python scripts/run_experiment4_load_distribution.py` | [`experiment4/results/`](experiment4/results) (`load_result_overview.csv`, `load_imbalance_vs_user_scale.png`) | Load imbalance index $I_L$ reduced by **92.23%** avg (100% win rate); replay **92.13%**; avg utility gain **+10.27%** |
| Sec. 5.5 | Exp. 5: Full runtime & assignment scalability ($N \le 5000, M \le 50$) | `python scripts/run_experiment5_runtime_scalability.py` | [`experiment5/results/`](experiment5/results) (`runtime_overview.csv`, `full_runtime_main_table.md`) | Avg extra online time **+1.72 ms** (**0.03%** over RR; S6: 21025.20 ms vs. 21019.39 ms); avg utility gain **+14.38%** |

To regenerate plots directly from the archived CSV files without re-running simulations:

```bash
python scripts/redraw_experiment1.py --out-dir tmp_plots/exp1
python scripts/redraw_experiment2.py --out-dir tmp_plots/exp2
python scripts/redraw_experiment3.py --out-dir tmp_plots/exp3
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@inproceedings{xia2026cara,
  title     = {Capacity-Aware Task Assignment for Reliability-Aware Multi-User Mobile Edge Computing},
  author    = {Xia, Sihan and Liu, Yijun and Wu, Jing and Hu, Wei},
  booktitle = {International Conference on Intelligent Computing (ICIC 2026)},
  year      = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
