"""Trains every run of the design, several at a time, and runs their held-out evaluations.

    python train.py smoke     a few minutes: a short test of the whole pipeline (into results/smoke/). Run it first.
    python train.py goal      calibrate the success milestone G with ball-blind policies -> results/goal.json
    python train.py tune      learning-rate sweep in Setting B: 2 algorithms x 3 rates x 5 seeds, no held-out games
    python train.py select    pick each algorithm's learning rate from the validation games -> results/tuned.json
    python train.py main      the Part 2 and Part 3 runs and all held-out evaluations (needs tuned.json)
    python train.py all       goal, tune, select and main, in this order

-j N runs N jobs at the same time (default 6). Finished runs and evaluations are skipped, so every step can be
stopped and started again.
"""
import argparse
import json
import os
import sys
import time

import pandas as pd
from joblib import Parallel, delayed

import agent
from analysis import select_lr
from config import EVAL_SEEDS, FACTORS, LR_GRID, N_JOBS, RESULTS, SEEDS, read, run_name

HELD_OUT = ("B", "greedy", "final", False)     # (setting, mode, checkpoint, trace) of one held-out evaluation


def tune_jobs():
    """The learning-rate sweep in Setting B. It is the tuning, and later Part 3's "update size" experiment."""
    return [dict(algo=algo, setting="B", seed=seed, hp=dict(learning_rate=lr), evals=[])
            for algo, grid in LR_GRID.items() for lr in grid for seed in SEEDS]


def main_jobs(tuned):
    """Every run of Parts 2 and 3 with the held-out evaluations it needs."""
    jobs = [dict(job, evals=[HELD_OUT]) for job in tune_jobs()]                 # Part 3: update size
    for algo in ("DQN", "PPO"):
        base = dict(learning_rate=tuned[algo])
        for seed in SEEDS:
            for setting in "ABC":                                               # Part 2
                evals = [(setting, "greedy", "final", True), (setting, "sample", "final", False),
                         (setting, "greedy", "100000", False), (setting, "greedy", "0", False)]
                if setting == "B":
                    evals.append(("D", "greedy", "final", True))               # Setting D: B agents, no training
                jobs.append(dict(algo=algo, setting=setting, seed=seed, hp=base, evals=evals))
            for algos, alternatives in FACTORS.values():                        # Part 3: the other factors
                if algo in algos:
                    jobs += [dict(algo=algo, setting="B", seed=seed, hp={**base, **alt}, evals=[HELD_OUT])
                             for alt in alternatives]
    return merge(jobs)


def merge(jobs):
    """One job per run folder, with the evaluations of all its duplicates (a trace is kept if any asks for it)."""
    runs = {}
    for job in jobs:
        run = runs.setdefault(run_name(job["algo"], job["setting"], job["seed"], **job["hp"]), dict(job, evals={}))
        for setting, mode, checkpoint, trace in job["evals"]:
            run["evals"][setting, mode, checkpoint] = run["evals"].get((setting, mode, checkpoint), False) or trace
    merged = [dict(run, evals=[(*key, trace) for key, trace in run["evals"].items()]) for run in runs.values()]
    return sorted(merged, key=lambda job: job["algo"] != "DQN")   # DQN runs take ~4x longer: start them first


def run_jobs(jobs, n_jobs):
    start = time.time()
    print(f"{len(jobs)} runs, {n_jobs} at a time", flush=True)
    Parallel(n_jobs=n_jobs, verbose=10)(delayed(agent.job)(**job) for job in jobs)
    print(f"finished in {(time.time() - start) / 60:.0f} min", flush=True)


def select():
    tuned, table = select_lr()
    print(table, "\nchosen:", tuned)
    with open(os.path.join(RESULTS, "tuned.json"), "w") as f:
        json.dump(tuned, f, indent=1)


def smoke():
    """Trains both algorithms for 20k steps, evaluates 3 held-out games with a trace, and runs the tuning rule and
    a what-if replay. If this passes, the long runs should too."""
    out = os.path.join(RESULTS, "smoke")
    for algo in ("DQN", "PPO"):
        run = agent.train(algo, "B", 0, dict(learning_rate=LR_GRID[algo][1]), out=out, budget=20_000)
        print(agent.evaluate(run, "B", trace=True, seeds=EVAL_SEEDS[:3]))
        trace = pd.read_csv(os.path.join(run, "trace_B_greedy_final.csv.gz"))
        game = trace[trace.seed == EVAL_SEEDS[0]]
        print(agent.what_if(run, "B", EVAL_SEEDS[0], game.action.astype(int).values, t=10, n=3))
    print(select_lr(out)[1])
    print("Smoke test passed. Results are in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["smoke", "goal", "tune", "select", "main", "all"])
    parser.add_argument("-j", "--jobs", type=int, default=N_JOBS, help="runs at the same time")
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    if args.step == "smoke":
        smoke()
    if args.step in ("goal", "all"):
        print("success milestone G =", agent.calibrate_goal(args.jobs))
    if args.step in ("tune", "all"):
        run_jobs(merge(tune_jobs()), args.jobs)
    if args.step in ("select", "all"):
        select()
    if args.step in ("main", "all"):
        if read("tuned.json") is None:
            sys.exit("results/tuned.json is missing: run `python train.py select` first.")
        run_jobs(main_jobs(read("tuned.json")), args.jobs)
