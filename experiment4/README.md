# Experiment 4: Load Distribution and CARA Mechanism Validation

This experiment compares `Baseline-RR` (`mode="rr"`) and `Baseline-CARA` (`mode="cara"`) under identical task generation, BPSO offloading search, closed-form resource allocation, reliability model, utility model, and reliability threshold.

## Run

Full reproduction:

```bash
python scripts/run_experiment4_load_distribution.py
```

Default parameters: `repeats=24`, `particles=30`, `iterations=50`, `N in {20, 35, 50, 65, 80}`, resource levels `low`, `medium`, `high`.

Quick smoke run into a separate output directory:

```bash
python scripts/run_experiment4_load_distribution.py --repeats 1 --particles 4 --iterations 2 --out-dir tmp_exp4_smoke
```

## Outputs (`experiment4/results/`)

- `load_e2e_runs.csv`, `load_e2e_summary.csv`, `load_e2e_pair_runs.csv`, `load_e2e_pair_summary.csv`
- `load_replay_runs.csv`, `load_replay_summary.csv`, `load_replay_pair_runs.csv`, `load_replay_pair_summary.csv`
- `load_replay_overview.csv`, `load_result_overview.csv`
- `load_imbalance_vs_user_scale.png`: Fig. 3 in the paper
- `normalized_load_distribution_medium_n80.png`, `load_imbalance_utility_scatter.png`
- `paper_experiment4_analysis.md`
