# Experiment 2: Sensitivity to Input Data Size

This experiment fixes `N = 40` and varies task input data size across `{200, 400, 600, 800, 1000}` KB under `low`, `medium`, and `high` resource levels (`repeats = 24`).

## Run

Full reproduction:

```bash
python scripts/run_experiment2_input_data.py
```

Redraw figure from the archived CSV:

```bash
python scripts/redraw_experiment2.py
```

## Outputs (`experiment2/results/`)

- `paper_experiment2_input_data.csv`: averaged utility across methods and relative gain over Original.
- `paper_experiment2_input_data.png`: three-panel line plot across resource levels.
