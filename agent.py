"""Training and evaluating agents. Each training run gets its own folder, results/runs/<run name>/:

    config.json        configuration (all hyperparameters), seeds, steps, updates, runtime, software and hardware.
                       Written last, so it marks a finished run.
    curve.csv          the learning curve: every validation game, every EVAL_EVERY agent steps
    progress.csv       Stable-Baselines3's training log (losses, entropy, ...)
    monitor/           one row per full training game (return, length, score, frames)
    model.zip          the final network; model_0.zip and model_100000.zip are the checkpoints
    eval_<setting>_<mode>_<checkpoint>.csv     held-out games (mode greedy or sample)
    trace_<setting>_<mode>_<checkpoint>.csv.gz one row per step of those games
"""
import json
import os
import platform
import time

import ale_py
import gymnasium as gym
import numpy as np
import pandas as pd
import stable_baselines3 as sb3
import torch
from joblib import Parallel, delayed
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from breakout import ACTIONS, LIVES, RAM, LifeLoss, make_env, rule, track_rule
from config import (BUDGET, CAL_SEEDS, CHECKPOINTS, EPSILON_EVAL, EVAL_EVERY, EVAL_SEEDS, FRAMESKIP, HP, LUCK,
                    MAX_STEPS, N_ENVS, N_JOBS, NET, NOOP_MAX, PADDLE_RANGE, RESULTS, RUNS, SETTINGS, STACK, VAL_SEEDS,
                    run_name)

torch.set_num_threads(1)    # small networks: one thread per process is fastest, and several runs share the CPU
ALGOS = {"DQN": DQN, "PPO": PPO}
TRACE = ["seed", "t", "action", "v0", "v1", "v2", "v3", *RAM, "lives", "sticky", "reward", "score"]
WHOLE = ["seed", "t", "action", *RAM, "lives", "sticky", "score"]      # trace columns stored as integers
MACHINE = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
               gymnasium=gym.__version__, ale_py=ale_py.__version__, sb3=sb3.__version__,
               platform=platform.platform(), cpu=platform.processor(), cores=os.cpu_count())


# ---- Acting and playing (parameters frozen) ---------------------------------------------------------------------

def act(agent, obs, env, greedy=True, rng=None):
    """The action, and the agent's values for the 4 actions: Q-values (DQN), probabilities (PPO), NaN for a rule.
    greedy: DQN takes the highest Q-value and PPO the most likely action. Otherwise (the extra "sample" mode) DQN
    takes a random action with probability EPSILON_EVAL and PPO samples from its policy."""
    if not isinstance(agent, (DQN, PPO)):
        return int(agent(env, rng)), np.full(4, np.nan)
    with torch.no_grad():
        x = agent.policy.obs_to_tensor(obs)[0]
        if isinstance(agent, DQN):
            values = agent.q_net(x)[0].cpu().numpy().astype(float)
            action = rng.integers(4) if not greedy and rng.random() < EPSILON_EVAL else values.argmax()
        else:
            values = agent.policy.get_distribution(x).distribution.probs[0].cpu().numpy().astype(float)
            action = values.argmax() if greedy else rng.choice(4, p=values / values.sum())
    return int(action), values


def play(agent, setting, seeds, greedy=True, trace=False):
    """One full game per seed, without any parameter update. `agent` is an SB3 model or a rule.
    Returns one row per game and (trace=True) one row per step: what the agent saw, its values and action,
    how many frames stickiness changed, and the reward and score that followed."""
    env = make_env(setting)
    games, steps = [], []
    for seed in seeds:
        seed = int(seed)
        rng = np.random.default_rng(seed)        # only for the random actions of the sample mode and the rules
        obs, info = env.reset(seed=seed)
        done, ret = False, 0.0
        while not done:
            action, values = act(agent, obs, env, greedy, rng)
            state = [seed, env.t, action, *values, *env.ram[list(RAM.values())], env.lives]
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ret += reward
            if trace:
                steps.append(state + [info["sticky"], reward, info["score"]])
        games.append(dict(seed=seed, score=info["score"], ret=ret, length=env.t, frames=info["frames"],
                          lives_lost=LIVES - info["lives"], truncated=truncated))
    trace_table = pd.DataFrame(steps, columns=TRACE).astype({c: int for c in WHOLE}) if trace else None
    return pd.DataFrame(games), trace_table


def load(run, checkpoint="final"):
    """A saved agent. checkpoint: 'final', or the step of a checkpoint ('0', '100000')."""
    algo = os.path.basename(run).split("_")[0]
    name = "model" if checkpoint == "final" else f"model_{checkpoint}"
    return ALGOS[algo].load(os.path.join(run, name), device="cpu")


def evaluate(run, setting, mode="greedy", checkpoint="final", trace=False, seeds=EVAL_SEEDS):
    """Held-out games of a saved agent, cached in its run folder (mode: greedy or sample)."""
    path = os.path.join(run, f"eval_{setting}_{mode}_{checkpoint}.csv")
    trace_path = os.path.join(run, f"trace_{setting}_{mode}_{checkpoint}.csv.gz")
    if not os.path.exists(path) or (trace and not os.path.exists(trace_path)):
        games, steps = play(load(run, checkpoint), setting, seeds, mode == "greedy", trace)
        if trace:
            steps.to_csv(trace_path, index=False, float_format="%.4g")
        games.to_csv(path, index=False)              # written last: marks the evaluation as finished
    return pd.read_csv(path)


def evaluate_rule(name, setting, seeds=EVAL_SEEDS, folder="reference"):
    """Games of a reference rule, cached in results/<folder>/ (held-out seeds by default)."""
    path = os.path.join(RESULTS, folder, f"{name}_{setting}.csv")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        play(rule(name), setting, seeds)[0].to_csv(path, index=False)
    return pd.read_csv(path)


def calibrate_goal(n_jobs=N_JOBS):
    """The success milestone G: the lowest score that no ball-blind policy reaches in more than LUCK of its
    calibration games, in Setting A or B. The games are kept in results/calibration/, G in results/goal.json."""
    tasks = [(name, setting) for name in ("random", "NOOP", "LEFT", "RIGHT") for setting in "AB"]
    games = Parallel(n_jobs=n_jobs)(delayed(evaluate_rule)(name, s, CAL_SEEDS, "calibration") for name, s in tasks)
    table = pd.concat([g.assign(policy=name, setting=s) for (name, s), g in zip(tasks, games)])

    def worst_share(g):                          # the highest share of games reaching g, over policies and settings
        return table.groupby(["policy", "setting"]).score.apply(lambda s: (s >= g).mean()).max()

    goal = next(g for g in range(1, int(table.score.max()) + 2) if worst_share(g) <= LUCK)
    with open(os.path.join(RESULTS, "goal.json"), "w") as f:
        json.dump(dict(goal=goal, luck=LUCK, policies=["random", "NOOP", "LEFT", "RIGHT"], settings=["A", "B"],
                       seeds=[CAL_SEEDS[0], CAL_SEEDS[-1]]), f, indent=1)
    return goal


# ---- Training ---------------------------------------------------------------------------------------------------

class Curve(BaseCallback):
    """The learning curve (10 greedy validation games every EVAL_EVERY agent steps) and the checkpoints.
    Both happen at the start of a rollout, so they include the updates on all data collected so far."""

    def __init__(self, run, setting):
        super().__init__()
        self.run, self.setting = run, setting
        self.games, self.next_point, self.val_seconds = [], 0, 0.0
        self.saves = list(CHECKPOINTS)

    def _on_training_start(self):
        self.start = time.time()

    def _on_rollout_start(self):
        while self.saves and self.model.num_timesteps >= self.saves[0]:
            self.model.save(os.path.join(self.run, f"model_{self.saves.pop(0)}"))
        if self.model.num_timesteps >= self.next_point:
            self.point()

    def _on_step(self):
        return True

    def minutes(self):
        """Training time so far, without the time spent on validation games."""
        return (time.time() - self.start - self.val_seconds) / 60

    def point(self):
        start, minutes = time.time(), self.minutes()
        steps = self.model.num_timesteps
        games, _ = play(self.model, self.setting, VAL_SEEDS)
        self.games.append(games.assign(steps=steps, minutes=minutes))
        pd.concat(self.games).to_csv(os.path.join(self.run, "curve.csv"), index=False)
        self.next_point = steps // EVAL_EVERY * EVAL_EVERY + EVAL_EVERY
        self.val_seconds += time.time() - start


def train(algo, setting, seed, hp, out=RUNS, budget=BUDGET):
    """Trains one agent into its own folder and returns the folder. A finished run is skipped."""
    run = os.path.join(out, run_name(algo, setting, seed, **hp))
    if os.path.exists(os.path.join(run, "config.json")):
        return run
    os.makedirs(run, exist_ok=True)
    env = make_vec_env(lambda: make_env(setting), N_ENVS[algo], wrapper_class=LifeLoss,
                       monitor_dir=os.path.join(run, "monitor"), monitor_kwargs=dict(info_keywords=("score", "frames")))
    params = {**HP[algo], **hp}
    model = ALGOS[algo]("MlpPolicy", env, seed=seed, device="cpu",
                        policy_kwargs=dict(net_arch=NET, activation_fn=torch.nn.ReLU), **params)
    env.seed(100 * seed)   # game seeds 100*seed + i, so different training seeds never share a game seed
    model.set_logger(configure(run, ["csv"]))
    curve = Curve(run, setting)
    model.learn(budget, callback=curve)
    minutes = curve.minutes()
    model.save(os.path.join(run, "model"))
    curve.point()                                    # the last point of the curve: the final model
    minibatches = 1 if algo == "DQN" else N_ENVS[algo] * params["n_steps"] // params["batch_size"]
    record = dict(algo=algo, setting=setting, seed=seed, game_seeds=f"{100 * seed}..{100 * seed + N_ENVS[algo] - 1}",
                  hp=params, net=NET, activation="ReLU", n_envs=N_ENVS[algo], budget=budget,
                  steps=int(model.num_timesteps), updates=int(model._n_updates * minibatches),
                  minutes=minutes, validation_minutes=curve.val_seconds / 60, parallel_runs=N_JOBS,
                  env=dict(SETTINGS[setting], frameskip=FRAMESKIP, stack=STACK, max_steps=MAX_STEPS, noop_max=NOOP_MAX,
                           paddle_range=PADDLE_RANGE, life_loss_ends_training_episode=True),
                  **MACHINE)
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(record, f, indent=1)
    return run


def job(algo, setting, seed, hp, evals=()):
    """One parallel job: train if needed, then each held-out evaluation (setting, mode, checkpoint, trace)."""
    run = train(algo, setting, seed, hp)
    for evaluation in evals:
        evaluate(run, *evaluation)
    return run


# ---- What if? (Part 4) ------------------------------------------------------------------------------------------

def replay(setting, seed, actions, t, render=False):
    """The game of a recorded episode just before step t: the same seed and the same actions give the same game."""
    env = make_env(setting, render)
    env.reset(seed=int(seed))
    for a in actions[:t]:
        env.step(int(a))
    return env


def frames(setting, seed, actions, steps):
    """Screen images just before the given steps of a recorded episode."""
    env, images = make_env(setting, render=True), {}
    env.reset(seed=int(seed))
    for t, a in enumerate(actions):
        if t in steps:
            images[t] = env.render()
        if t >= max(steps):
            break
        env.step(int(a))
    return images


def what_if(run, setting, seed, actions, t, n=20, max_steps=200):
    """Was a decision poor, or was the outcome bad luck? From the state just before step t of a recorded episode,
    play on in five ways until the ball has come down and gone back up (kept) or a life is lost:
        policy       the agent's greedy policy
        first X      action X at step t, then the agent's policy (FIRE is left out: it equals NOOP in play)
        track        the hand-written tracking rule
    Each plan is repeated n times with new sticky-action noise (once in Setting A, which has none).
    Returns the share of repeats that lose a life, and the mean number of steps played, per plan."""
    agent, env = load(run), replay(setting, seed, actions, t)
    start, rows = env.snapshot(), []
    for plan in ["policy", "first NOOP", "first RIGHT", "first LEFT", "track"]:
        for k in range(n if env.sticky > 0 else 1):
            env.restore(start, np.random.default_rng(k))
            rows.append(dict(plan=plan, **_play_out(env, agent, plan, max_steps)))
    return pd.DataFrame(rows).groupby("plan", sort=False).mean()


def _play_out(env, agent, plan, max_steps):
    lives, y, falling = env.lives, int(env.ram[RAM["ball_y"]]), False
    for i in range(max_steps):
        if plan == "track":
            action = track_rule(env)
        elif plan.startswith("first") and i == 0:
            action = ACTIONS.index(plan.split()[1])
        else:
            action = act(agent, env.obs(), env)[0]
        *_, terminated, truncated, info = env.step(action)
        new_y = int(env.ram[RAM["ball_y"]])
        if info["lives"] < lives:
            return dict(life_lost=1.0, steps=i + 1)
        if falling and 0 < new_y < y:                # the ball goes up again: the paddle hit it
            return dict(life_lost=0.0, steps=i + 1)
        falling, y = falling or new_y > y, new_y
        if terminated or truncated:
            break
    return dict(life_lost=0.0, steps=max_steps)
