# Experiment 1: Utility Comparison Under User Scales

This experiment evaluates offloading utility across resource levels (`low`, `medium`, `high`) and user scales `N in {20, 35, 50, 65, 80}` (`repeats = 24`).

## Run

Full reproduction:

```bash
python scripts/run_experiment1_user_scale.py
```

Redraw figures from the archived CSV:

```bash
python scripts/redraw_experiment1.py
```

## Outputs (`experiment1/results/`)

- `paper_strict_utility_avg.csv`: averaged utility, offload count, reliability, and gain percentage.
- `paper_strict_utility_avg.png`: grouped bar chart corresponding to Fig. 1 in the paper.
- `paper_strict_our_advantage_combined.png`: relative improvement curves vs. Original, JTORA, and NFA.
- `paper_strict_our_advantage_vs_original.png`, `paper_strict_our_advantage_vs_jtora.png`, `paper_strict_our_advantage_vs_nfa.png`: individual baseline comparison plots.
