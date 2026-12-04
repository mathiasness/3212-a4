"""Reading the results back: one row per trained agent, tables across agents, learning curves, traces and plots.

Held-out games are always summarised per trained agent first. Games of different agents are never pooled as if
they were independent training runs; tables show the mean ± sd and the range across agents.
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import agent
from breakout import LEFT, RIGHT, TRACK_OFFSET
from config import LR_GRID, N_JOBS, RESULTS, RUNS, SEEDS, WALL, read, run_name

FIGURES = os.path.join(RESULTS, "figures")
COLORS = {"DQN": "#2a78d6", "PPO": "#eb6834"}     # one fixed colour per algorithm in every figure
RAMPS = {"DQN": ["#9ec5f4", "#2a78d6", "#104281"],  # light to dark = low to high value of a varied hyperparameter
         "PPO": ["#f6b89c", "#eb6834", "#a33d12"]}
HP_COLUMNS = ["learning_rate", "gamma", "exploration_fraction", "exploration_final_eps", "ent_coef", "n_epochs"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e1e0d9",
                     "grid.linewidth": 0.8, "font.size": 9, "legend.frameon": False, "figure.dpi": 110})


# ---- Decisions and run folders ----------------------------------------------------------------------------------

def goal():
    """The success milestone G (results/goal.json, written by `python train.py goal`)."""
    found = read("goal.json")
    if found is None:
        raise FileNotFoundError("results/goal.json is missing: run `python train.py goal` first")
    return found["goal"]


def tuned():
    """The chosen learning rates (results/tuned.json, written by `python train.py select`)."""
    found = read("tuned.json")
    if found is None:
        raise FileNotFoundError("results/tuned.json is missing: run `python train.py select` first")
    return found


def run_dir(algo, setting, seed, **hp):
    return os.path.join(RUNS, run_name(algo, setting, seed, **hp))


def runs(algo, setting="B", seeds=SEEDS, **hp):
    """The run folders of one configuration, one per seed. The learning rate is the tuned one unless given."""
    hp = {"learning_rate": tuned()[algo], **hp}
    return [run_dir(algo, setting, seed, **hp) for seed in seeds]


def load_config(run):
    with open(os.path.join(run, "config.json")) as f:
        return json.load(f)


def train_games(run):
    """The full training games of a run (Monitor logs), in the order they ended."""
    logs = [pd.read_csv(f, skiprows=1) for f in sorted(glob.glob(os.path.join(run, "monitor", "*.csv")))]
    games = pd.concat(logs).sort_values("t", kind="stable")
    return games.assign(steps=games.l.cumsum())


# ---- Outcomes and tables ------------------------------------------------------------------------------------------

def outcome(games, G):
    """success: the score reached G before the game ended; failure: game over below G; truncated: step cap below G."""
    return np.where(games.score >= G, "success", np.where(games.truncated, "truncated", "failure"))


def summarize(games, G):
    """The required measures for the held-out games of ONE trained agent."""
    o = outcome(games, G)
    return dict(success=np.mean(o == "success"), failure=np.mean(o == "failure"), truncated=np.mean(o == "truncated"),
                cleared=np.mean(games.score >= WALL), ret=games.ret.mean(), score=games.score.mean(),
                len_success=games.length[o == "success"].mean(), len_failure=games.length[o == "failure"].mean(),
                lives_lost=games.lives_lost.mean(),
                steps_per_life=(games.length / games.lives_lost.clip(lower=1)).mean())


def evaluate_all(run_dirs, setting=None, mode="greedy", checkpoint="final", trace=False, n_jobs=N_JOBS):
    """Runs the missing held-out evaluations in parallel (default: each agent in the setting it was trained in)."""
    Parallel(n_jobs=n_jobs)(
        delayed(agent.evaluate)(run, setting or load_config(run)["setting"], mode, checkpoint, trace)
        for run in run_dirs)


def agents(run_dirs, setting=None, mode="greedy", checkpoint="final"):
    """One row per trained agent: its configuration, training record (from config.json and the Monitor logs) and
    the summary of its held-out games in `setting` (default: the setting it was trained in)."""
    G, rows = goal(), []
    for run in run_dirs:
        cfg = load_config(run)
        played_in = setting or cfg["setting"]
        games = agent.evaluate(run, played_in, mode, checkpoint)     # read from disk; played first if missing
        training = train_games(run)
        rows.append(dict(run=os.path.basename(run), path=run, algo=cfg["algo"], train=cfg["setting"],
                         eval=played_in, seed=cfg["seed"], **{k: cfg["hp"].get(k) for k in HP_COLUMNS},
                         steps=cfg["steps"], frames=training.frames.sum(), updates=cfg["updates"],
                         minutes=cfg["minutes"], train_return=training.r.tail(100).mean(), **summarize(games, G)))
    return pd.DataFrame(rows)


def _fmt(x):
    return "" if pd.isna(x) else f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.2f}"


def table(df, by, cols=("success", "failure", "truncated", "score", "ret", "len_success", "len_failure",
                        "lives_lost", "steps", "frames", "updates", "minutes")):
    """Mean ± sd across trained agents with [min, max], one row per group; n = the number of agents."""
    groups = df.groupby(list(by))[list(cols)]
    mean, sd, low, high = (groups.agg(f).map(_fmt) for f in ("mean", "std", "min", "max"))
    return (mean + " ± " + sd + " [" + low + ", " + high + "]").assign(n=groups.size())


# ---- Learning curves --------------------------------------------------------------------------------------------

def curves(run_dirs):
    """Learning-curve points: per run and point, the mean of its 10 validation games. Nothing is smoothed."""
    G, out = goal(), []
    for run in run_dirs:
        cfg = load_config(run)
        games = pd.read_csv(os.path.join(run, "curve.csv"))
        points = (games.assign(success=games.score >= G)
                  .groupby("steps", as_index=False)
                  .agg(score=("score", "mean"), success=("success", "mean"), length=("length", "mean"),
                       minutes=("minutes", "first")))
        out.append(points.assign(run=os.path.basename(run), algo=cfg["algo"], setting=cfg["setting"],
                                 seed=cfg["seed"], **{k: cfg["hp"].get(k) for k in HP_COLUMNS}))
    return pd.concat(out, ignore_index=True)


def plot_curves(ax, points, by="algo", metric="success", x="steps", colors=COLORS, label=str):
    """Mean over seeds (line) ± sd (band), and one thin line per seed."""
    for key, group in points.groupby(by, sort=False):
        per_point = group.groupby("steps")
        mean, sd, xs = per_point[metric].mean(), per_point[metric].std(), per_point[x].mean()
        line, = ax.plot(xs, mean, color=colors.get(key), lw=2, label=label(key))
        ax.fill_between(xs, mean - sd, mean + sd, color=line.get_color(), alpha=0.15, lw=0)
        for _, one in group.groupby("run"):
            ax.plot(one[x], one[metric], color=line.get_color(), lw=0.6, alpha=0.4)
    ax.set(xlabel="agent steps" if x == "steps" else "training minutes", ylabel=f"validation {metric}")
    ax.legend()


def max_drop(points, metric="score"):
    """Per run: the largest fall of its learning curve below an earlier peak, as a share of that peak."""
    def drop(values):
        peak = values.cummax()
        return ((peak - values) / peak.where(peak > 0)).max()
    return points.sort_values("steps").groupby("run")[metric].apply(drop)


def untrained_level(run_dirs):
    """The best validation score of any of these networks before training (the step-0 point of their curves)."""
    points = curves(run_dirs)
    return points[points.steps == 0].score.max()


def stuck(points, level):
    """Per run: True if its learning curve never rose above `level` after training started, i.e. the run never
    left the level of an untrained network."""
    return points[points.steps > 0].groupby("run").score.max() <= level + 1e-9


def select_lr(root=RUNS, window=100_000):
    """The tuning rule. Per algorithm: the learning rate with the highest mean validation score over the last
    `window` agent steps of each finished run, averaged over the seeds. Uses validation games only."""
    rows = []
    for algo, grid in LR_GRID.items():
        for lr in grid:
            for seed in SEEDS:
                run = os.path.join(root, run_name(algo, "B", seed, learning_rate=lr))
                if os.path.exists(os.path.join(run, "config.json")):
                    games = pd.read_csv(os.path.join(run, "curve.csv"))
                    late = games[games.steps >= games.steps.max() - window]
                    rows.append(dict(algo=algo, learning_rate=lr, seed=seed, score=late.score.mean()))
    if not rows:
        raise FileNotFoundError(f"no finished learning-rate runs in {root}: run `python train.py tune` first")
    table = pd.DataFrame(rows).groupby(["algo", "learning_rate"]).score.agg(["mean", "std", "count"])
    chosen = {algo: float(table.loc[algo]["mean"].idxmax()) for algo in table.index.unique("algo")}
    return chosen, table


# ---- Training records (config.json, and Stable-Baselines3's progress.csv: one row per logged update) -------------

def training_log(run):
    return pd.read_csv(os.path.join(run, "progress.csv"))


def policy_entropy(run, window=100_000):
    """PPO: the policy's mean entropy over the last `window` training steps (ln 4 = 1.39 when all four actions are
    equally likely, 0 when one action is always chosen). NaN for DQN, which has no action distribution."""
    log = training_log(run)
    if "train/entropy_loss" not in log:
        return np.nan
    steps = log["time/total_timesteps"]
    return -log.loc[steps >= steps.max() - window, "train/entropy_loss"].mean()


def early_clip(run, window=50_000):
    """PPO: the largest share of samples clipped in one update during the first `window` training steps, i.e. how
    far the first updates tried to move the policy. NaN for DQN."""
    log = training_log(run)
    if "train/clip_fraction" not in log:
        return np.nan
    return log.loc[log["time/total_timesteps"] <= window, "train/clip_fraction"].max()


def reuse(run):
    """How often each collected step is used in a gradient update, on average: updates x batch size / steps.
    For PPO this is the number of epochs; for DQN, how often the replay buffer draws a step."""
    cfg = load_config(run)
    return cfg["updates"] * cfg["hp"]["batch_size"] / cfg["steps"]


def horizon(run):
    """How many steps ahead the agent effectively looks: 1/(1-γ) for DQN, and 1/(1-γλ) for PPO's advantage
    estimate (GAE), beyond which PPO relies on its value estimate."""
    hp = load_config(run)["hp"]
    return 1 / (1 - hp["gamma"] * hp.get("gae_lambda", 1.0))


# ---- Traces (one row per step of the held-out games) ---------------------------------------------------------------

def trace(run, setting=None, mode="greedy", checkpoint="final"):
    """The per-step record of an agent's held-out games, with derived columns:
    falling (the ball moves down), dx (ball x minus the paddle's hitting point; > 0: the ball is to the right),
    move (+1 RIGHT, -1 LEFT, 0 otherwise), switch (LEFT <-> RIGHT from one step to the next), margin (gap between
    the best and second-best value: Q-values for DQN, probabilities for PPO)."""
    setting = setting or load_config(run)["setting"]
    steps = pd.read_csv(os.path.join(run, f"trace_{setting}_{mode}_{checkpoint}.csv.gz"))
    steps["dy"] = steps.groupby("seed").ball_y.diff()
    steps["falling"] = (steps.dy > 0) & (steps.ball_y > 0)
    steps["dx"] = steps.ball_x - steps.paddle_x - TRACK_OFFSET
    steps["move"] = np.select([steps.action == RIGHT, steps.action == LEFT], [1, -1], 0)
    steps["switch"] = steps.groupby("seed").move.diff().abs() == 2
    values = np.sort(steps[["v0", "v1", "v2", "v3"]].values, axis=1)
    steps["margin"] = values[:, -1] - values[:, -2]
    return steps.assign(run=os.path.basename(run))


def steps_to(steps, G):
    """Per game: the number of agent steps until the score reached G (NaN if it never did)."""
    return (steps[steps.score >= G].groupby("seed").t.min() + 1).reindex(steps.seed.unique())


def distinct(steps):
    """How many different games an agent played: games with exactly the same actions count once."""
    return steps.groupby("seed").action.apply(lambda a: a.values.tobytes()).nunique()


def bricks(steps):
    """Per traced game: the bricks broken (agent steps in which the score rose) and the points they gave."""
    gained = steps.groupby("seed").score.diff().fillna(steps.score)
    scored = gained > 0
    return pd.DataFrame({"bricks": scored.groupby(steps.seed).sum(),
                         "points": gained.where(scored, 0).groupby(steps.seed).sum()})


def falls(game):
    """One row per fall of the ball in ONE game (a trace with derived columns): its first and last falling step,
    how it ended (hit: the paddle sent the ball back up; lost: a life was lost), the paddle's position at the
    start, `lead` (steps from the paddle's first move in the fall to the last falling step; 0 = it never moved),
    dx at the last falling step, and the frames changed by sticky actions during the fall."""
    g = game.reset_index(drop=True)
    falling = g.falling.values
    rows = []
    for s in np.flatnonzero(falling & ~np.r_[False, falling[:-1]]):
        e = s
        while e + 1 < len(g) and falling[e + 1]:
            e += 1
        lost = e + 1 >= len(g) or g.lives[e + 1] < g.lives[e]      # a fall at the very end of a game is the last life
        moves = np.flatnonzero(g.move.values[s:e + 1])
        rows.append(dict(start=int(g.t[s]), last=int(g.t[e]), end="lost" if lost else "hit",
                         paddle_x=g.paddle_x[s], ball_x_last=g.ball_x[e], dx_last=g.dx[e],
                         lead=int(e - s - moves[0]) if len(moves) else 0, sticky=int(g.sticky.iloc[s:e + 1].sum()),
                         first_action=int(g.action[s])))
    return pd.DataFrame(rows, columns=["start", "last", "end", "paddle_x", "ball_x_last", "dx_last", "lead", "sticky",
                                       "first_action"])


def ball_timing(steps):
    """Per returned ball in traced games (a trace with derived columns): `fall`, the steps from the start of its fall
    to the hit, and `to_brick`, the steps from the hit to the brick it then breaks. Balls that come down again
    without breaking a brick are left out."""
    rows = []
    for _, game in steps.groupby("seed"):
        bricks = game.t[game.reward > 0].values
        f = falls(game)
        next_start = np.r_[f.start.values[1:], np.inf]
        for fall, nxt in zip(f.itertuples(), next_start):
            later = bricks[bricks > fall.last]
            if fall.end == "hit" and len(later) and later[0] < nxt:
                rows.append(dict(fall=fall.last + 1 - fall.start, to_brick=later[0] - fall.last - 1))
    return pd.DataFrame(rows, columns=["fall", "to_brick"])


# ---- Part 4: choosing episodes and decisions ------------------------------------------------------------------

def pick_episodes(games, G):
    """Part 4's ten episodes from `games` (held-out games with a 'run' column), chosen by a fixed rule:
    typical success / failure (3 each): from the agents for which this is the most common outcome, the games
        closest to the median score and length of that outcome over all agents (in interquartile ranges);
    surprising success / failure (2 each): the outcome from the agents that produce it least often (column p is
        the agent's share of games with this outcome); the highest-scoring successes and lowest-scoring failures.
    Each agent is used at most once per category while possible."""
    g = games.assign(outcome=outcome(games, G))
    share = g.groupby("run").outcome.value_counts(normalize=True).rename("p").reset_index()
    g = g.merge(share, on=["run", "outcome"])
    picked = []
    for kind in ("success", "failure"):
        pool = g[g.outcome == kind]
        if pool.empty:
            continue
        spread = {c: (pool[c].quantile(0.75) - pool[c].quantile(0.25)) or 1.0 for c in ("score", "length")}
        typical = pool[pool.p >= 0.5] if (pool.p >= 0.5).any() else pool
        distance = sum((typical[c] - pool[c].median()).abs() / spread[c] for c in spread)
        chosen = _one_per_agent(typical.assign(distance=distance).sort_values("distance"), 3)
        picked.append(chosen.assign(category=f"typical {kind}"))
        rest = pool.drop(chosen.index, errors="ignore").sort_values(["p", "score"], ascending=[True, kind == "failure"])
        picked.append(_one_per_agent(rest, 2).assign(category=f"surprising {kind}"))
    columns = ["category", "run", "seed", "outcome", "p", "score", "length", "lives_lost"]
    return pd.concat(picked)[columns].reset_index(drop=True)


def _one_per_agent(candidates, n):
    first = candidates.drop_duplicates("run").head(n)
    return pd.concat([first, candidates.drop(first.index).head(n - len(first))])


def decisions(game, G):
    """Three decisions in ONE game (a trace with derived columns), each the first step of a fall unless noted:
    the decisive fall: the first lost life, or for a success the last fall before the score reached G;
    the least certain decision: the falling step with the smallest gap between the two best values;
    the fall in which sticky actions changed the most frames (without sticky actions: the closest call)."""
    f, out = falls(game), []
    reached = game.t[game.score >= G]
    if len(reached):
        before = f[(f.end == "hit") & (f["last"] < reached.min())]
        if len(before):
            out.append((int(before.start.iloc[-1]), "last fall before the score reached G"))
    elif (f.end == "lost").any():
        out.append((int(f[f.end == "lost"].start.iloc[0]), "first lost life"))
    candidates = game[game.falling & ~game.t.isin([t for t, _ in out])]
    if len(candidates) and candidates.margin.notna().any():
        out.append((int(candidates.loc[candidates.margin.idxmin()].t), "least certain decision"))
    rest = f[~f.start.isin([t for t, _ in out])]
    if len(rest) and rest.sticky.max() > 0:
        out.append((int(rest.loc[rest.sticky.idxmax()].start), "most frames changed by sticky actions"))
    elif len(rest):
        out.append((int(rest.loc[rest.dx_last.abs().idxmax()].start), "closest call"))
    return pd.DataFrame(out, columns=["t", "why"])


# ---- Saving figures and tables with their sources ----------------------------------------------------------------

def _sources(name, paths):
    with open(os.path.join(FIGURES, f"{name}.sources.txt"), "w") as f:
        f.write("Made from these results (each run folder has its configuration in config.json and its logs):\n")
        f.write("\n".join(sorted({os.path.relpath(p, RESULTS) for p in paths})) + "\n")


def savefig(fig, name, paths):
    """Saves a figure as PNG and PDF in results/figures/, plus <name>.sources.txt listing the runs behind it."""
    os.makedirs(FIGURES, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    _sources(name, paths)


def save_table(df, name, paths):
    """Saves a table as CSV and as a LaTeX tabular in results/figures/, plus its sources."""
    os.makedirs(FIGURES, exist_ok=True)
    df.to_csv(os.path.join(FIGURES, f"{name}.csv"))
    flat = df.reset_index()

    def tex(x):
        return str(x).replace("±", r"$\pm$").replace("_", r"\_").replace("%", r"\%")

    lines = [r"\begin{tabular}{" + "l" * len(flat.columns) + "}", r"\toprule",
             " & ".join(map(tex, flat.columns)) + r" \\", r"\midrule"]
    lines += [" & ".join(map(tex, row)) + r" \\" for row in flat.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(FIGURES, f"{name}.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    _sources(name, paths)
