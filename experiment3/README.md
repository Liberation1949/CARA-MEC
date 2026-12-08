# Experiment 3: Stress Test Under Task Computation Workload

This experiment fixes `N = 40` and `input_data = 600` KB while varying task workload across `{500, 1000, 1500, 2000, 2500}` Megacycles (`repeats = 24`).

## Run

Full reproduction:

```bash
python scripts/run_experiment3_workload.py
```

Redraw figure from the archived CSV:

```bash
python scripts/redraw_experiment3.py
```

## Outputs (`experiment3/results/`)

- `paper_experiment3_workload.csv`: averaged utility across methods and relative gain over Original.
- `paper_experiment3_workload.png`: three-panel line plot corresponding to Fig. 2 in the paper.
