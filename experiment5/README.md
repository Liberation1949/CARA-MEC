# Experiment 5: Full Runtime Overhead and Scalability

This experiment evaluates runtime overhead from two complementary perspectives:

1. **Full online runtime**: shared BPSO offloading search, repeated candidate evaluation, final task-server assignment (`rr` vs. `cara`), closed-form resource allocation, reliability calculation, and utility evaluation across `S1..S6` up to `(N=5000, M=50)` (`full_repeats=3`).
2. **Auxiliary assignment-only runtime**: isolates the assignment module across main, task-scaling (`M=10, N in {100..5000}`), and server-scaling (`N=1000, M in {3..50}`) suites (`assignment_repeats=100`).

## Run

Full reproduction:

```bash
python scripts/run_experiment5_runtime_scalability.py
```

Quick smoke run into a separate output directory:

```bash
python scripts/run_experiment5_runtime_scalability.py --full-repeats 1 --assignment-repeats 3 --particles 4 --iterations 2 --out-dir tmp_exp5_smoke
```

## Outputs (`experiment5/results/`)

- Full online runtime: `full_runtime_runs.csv`, `full_runtime_method_summary.csv`, `full_runtime_pair_summary.csv`, `full_runtime_main_table.md`, `full_runtime_vs_user_scale.png`, `full_runtime_overhead_percent.png`
- Auxiliary assignment-only runtime: `assignment_aux_runs.csv`, `assignment_aux_method_summary.csv`, `assignment_aux_pair_summary.csv`, `assignment_aux_main_table.md`, `assignment_aux_by_scale_scenario.png`, `assignment_aux_vs_task_scale_m10.png`, `assignment_aux_vs_server_scale_n1000.png`
- Combined summaries: `runtime_overview.csv`, `paper_experiment5_analysis.md`
