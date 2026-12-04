# Assignment 4 – DQN vs PPO on Breakout (RAM)

## How to run

Run everything from this folder:

```bash
pip install -r requirements.txt
```

1. Run `00_check.ipynb`. It checks the game setup, calibrates the success milestone G and ends with a short smoke test of the whole pipeline (a few minutes).
2. Run the main experiment (about 2 hours with 6 runs in parallel):
   ```bash
   python train.py all
   ```
   It tunes the learning rates, then trains and evaluates all 100 runs. Finished runs are skipped, so you can stop and restart it.
3. Run the notebooks `01_tuning` to `05_predictions` in order. They make the figures and tables.

Options: `-j N` runs N runs at a time (default 6). `RESULTS=<folder>` writes the results to another folder.

## Files

| File | What it does |
|---|---|
| `config.py` | The whole design: settings A–D, seeds, budget, hyperparameters, learning-rate grid, Part 3 factors |
| `breakout.py` | The environment: random start, sticky actions, automatic serve, step penalty, step cap, reference rules |
| `agent.py` | Trains one run, evaluates it on the held-out games, records traces, calibrates G, replays what-if tests |
| `train.py` | The command line: `smoke`, `goal`, `tune`, `select`, `main`, `all` |
| `analysis.py` | Reads the results back: per-agent tables, learning curves, traces, figures saved with their sources |
| `00_check.ipynb` | Checks of the game setup, calibration of G, smoke test |
| `01_tuning.ipynb` | The learning-rate choice (validation games only) |
| `02_settings.ipynb` | Part 2: Settings A–D |
| `03_mechanisms.ipynb` | Part 3: the five factors |
| `04_episodes.ipynb` | Part 4: ten episodes, three decisions each |
| `05_predictions.ipynb` | The Part 1 predictions checked, and the diagnostic experiment |
| `requirements.txt` | Pinned package versions |
| `CHANGES.md` | Changes from the Part 1 prediction sheet |
| `train.log` | The log of our run of `python train.py all` |

## Results

`results/runs/<run>/` holds one training run: its configuration, seeds, runtime and versions (`config.json`), its logs and learning curve, the saved networks, and the held-out games and traces. Every figure and table in `results/figures/` has a `<name>.sources.txt` that lists the runs behind it.