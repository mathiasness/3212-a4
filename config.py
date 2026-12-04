"""The experimental design in one place: the game settings, seeds, budget, hyperparameters and the runs of each part.

The other files take their constants from here, so the design can be read (and changed) in this file alone.
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("RESULTS", os.path.join(ROOT, "results"))   # everything we produce goes here
RUNS = os.path.join(RESULTS, "runs")                                  # one folder per training run

# ---- The game -------------------------------------------------------------------------------------------------
FRAMESKIP = 4            # emulator frames per agent step
STACK = 4                # an observation is the RAM (128 bytes, scaled to [0, 1]) of the last 4 agent steps
MAX_STEPS = 10_000       # episode cap in agent steps; reaching it is a truncation
WALL = 432               # points for clearing the first wall of 108 bricks; this ends the episode (the sheet's success)
PADDLE_RANGE = (55, 191) # random start: the paddle is moved toward a random x in this range (RAM units) ...
NOOP_MAX = 30            # ... then 0-30 no-ops are played before the serve

SETTINGS = {
    "A": dict(sticky=0.0),                     # deterministic transitions
    "B": dict(sticky=0.25),                    # sticky actions: each frame repeats the previous frame's action, p = 0.25
    "C": dict(sticky=0.25, penalty=0.01),      # B plus a reward of -0.01 per agent step
    "D": dict(sticky=0.25, difficulty=1),      # B with the smaller paddle; only used to evaluate the B agents
}

# ---- Seeds (four separate lists, so tuning, curves, calibration and the final results never share a game) --------
SEEDS = [0, 1, 2, 3, 4]                        # training seeds, the same for both algorithms
VAL_SEEDS = list(range(10_000, 10_010))        # validation: learning curves and the tuning decision
EVAL_SEEDS = list(range(20_000, 20_200))       # held-out evaluation, 200 games per agent; never used for a decision
CAL_SEEDS = list(range(30_000, 30_200))        # calibration of the success milestone G (no trained agent involved)

# ---- Protocol -------------------------------------------------------------------------------------------------
BUDGET = 500_000          # agent steps per training run, the same for both algorithms
CHECKPOINTS = [0, 100_000]  # extra saved models: the untrained network, and P1's small budget
EVAL_EVERY = 25_000       # one learning-curve point (10 validation games) every 25k agent steps
EPSILON_EVAL = 0.05       # DQN's random-action rate in the extra "sample" evaluation mode
LUCK = 0.05               # G = the lowest score no ball-blind policy reaches in more than 5% of its games
N_JOBS = int(os.environ.get("N_JOBS", 6))   # training runs at the same time

# ---- Agents ---------------------------------------------------------------------------------------------------
NET = [256, 256]          # the same MLP (ReLU) for the Q-network, the actor and the critic
N_ENVS = {"DQN": 1, "PPO": 8}
HP = {  # rl-baselines3-zoo's Atari values, scaled to our budget. The learning rate comes from the tuning.
    "DQN": dict(buffer_size=100_000, learning_starts=10_000, batch_size=32, gamma=0.99, train_freq=4,
                target_update_interval=1_000, exploration_fraction=0.1, exploration_final_eps=0.05),
    "PPO": dict(n_steps=125, batch_size=250, n_epochs=4, gamma=0.99, gae_lambda=0.95, clip_range=0.1,
                ent_coef=0.01, vf_coef=0.5),   # 8 games x 125 steps = 1000 per rollout, so 500k = 500 rollouts
}

# Tuning: the same allowance for both, 3 learning rates x 5 seeds on Setting B, decided on validation games.
# Each grid spans the best rate of our pilot (the first attempt) and a rate that was unstable there.
# The same runs are Part 3's "update size" experiment.
LR_GRID = {"DQN": [1e-5, 1e-4, 1e-3], "PPO": [1e-4, 1e-3, 1e-2]}

# Part 3: one factor at a time, in Setting B, around the tuned configuration (baseline values in the comments)
FACTORS = {
    "exploration": (["DQN"], [dict(exploration_fraction=0.02, exploration_final_eps=0.01),   # baseline 0.1 -> 0.05
                              dict(exploration_fraction=0.5, exploration_final_eps=0.1)]),
    "horizon": (["DQN", "PPO"], [dict(gamma=0.9), dict(gamma=0.999)]),                       # baseline 0.99
    "policy_exploration": (["PPO"], [dict(ent_coef=0.0), dict(ent_coef=0.05)]),               # baseline 0.01
    "data_reuse": (["PPO"], [dict(n_epochs=1), dict(n_epochs=10)]),                           # baseline 4
}


def run_name(algo, setting, seed, **hp):
    """Folder name of a run, e.g. DQN_B_learning_rate=0.0001,gamma=0.9_s0."""
    return f"{algo}_{setting}_" + ",".join(f"{k}={v:g}" for k, v in hp.items()) + f"_s{seed}"


def read(name):
    """A decision file in results/ (goal.json, tuned.json), or None if it does not exist yet."""
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
