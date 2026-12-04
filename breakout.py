"""Breakout as used in every experiment: ALE Breakout with RAM observations, plus our own random start, frame skip,
sticky actions and automatic serve. CHANGES.md explains why each part differs from the plain ALE environment."""
import copy

import ale_py
import gymnasium as gym
import numpy as np

from config import FRAMESKIP, MAX_STEPS, NOOP_MAX, PADDLE_RANGE, SETTINGS, STACK, WALL

gym.register_envs(ale_py)

NOOP, FIRE, RIGHT, LEFT = range(4)          # Breakout's actions, in ALE's order
ACTIONS = ["NOOP", "FIRE", "RIGHT", "LEFT"]
RAM = dict(paddle_x=72, ball_x=99, ball_y=101)   # AtariARI annotations. ball_y grows while the ball falls; 0 = no ball
LIVES = 5
TRACK_OFFSET = 9      # ball_x - paddle_x when the paddle hits the ball (median in our pilot; checked in 00_check)


class Breakout(gym.Wrapper):
    """One full game of Breakout per episode.

    reset: move the paddle toward a random x, play 0-30 no-ops, serve. All drawn from the episode seed and never
        sticky, so one seed gives the same start state in every setting.
    step: one agent step is FRAMESKIP emulator frames. With sticky > 0, each frame repeats the previous frame's
        action with that probability (ALE's sticky actions; done here so we can log them and keep the serve clean).
        A lost life is followed by an automatic serve.
    end: game over, the first wall cleared (WALL points), or MAX_STEPS agent steps (truncation).
    reward: game points minus `penalty` per agent step. info["score"] is the score without the penalty, and
        info["sticky"] the number of frames in this step where stickiness replaced the chosen action.
    """

    STATE = ("t", "score", "frames", "last", "lives", "ram", "stack")   # what snapshot() saves besides the emulator

    def __init__(self, sticky=0.0, penalty=0.0, difficulty=0, render=False):
        env = gym.make("ALE/Breakout-v5", obs_type="ram", frameskip=1, repeat_action_probability=0.0,
                       difficulty=difficulty, render_mode="rgb_array" if render else None)
        super().__init__(env)
        self.sticky, self.penalty = sticky, penalty
        self.observation_space = gym.spaces.Box(0.0, 1.0, (128 * STACK,), np.float32)
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)   # all randomness of the episode: start and sticky frames
        self.ram, _ = self.env.reset(seed=seed)
        self.t = self.score = self.frames = 0
        self.last = NOOP                             # the action of the previous emulator frame
        target = int(self.rng.integers(PADDLE_RANGE[0], PADDLE_RANGE[1] + 1))
        for _ in range(60):                          # one frame at a time (about 3 RAM units), so 60 cross the screen
            dx = target - int(self.ram[RAM["paddle_x"]])
            if abs(dx) <= 3:
                break
            self._play(RIGHT if dx > 0 else LEFT, frames=1)
        for _ in range(int(self.rng.integers(NOOP_MAX + 1))):
            self._play(NOOP)
        self._serve()
        self.lives = self.unwrapped.ale.lives()
        self.stack = [self.ram.astype(np.float32) / 255] * STACK
        return self.obs(), self._info(sticky=0)

    def step(self, action):
        points, changed, over = self._play(int(action), sticky=True)
        if self.unwrapped.ale.lives() < self.lives and not over:
            self._serve()                            # a life was lost but the game goes on
        self.lives = self.unwrapped.ale.lives()
        self.t += 1
        self.stack = self.stack[1:] + [self.ram.astype(np.float32) / 255]
        terminated = over or self.score >= WALL
        truncated = not terminated and self.t >= MAX_STEPS
        return self.obs(), points - self.penalty, terminated, truncated, self._info(changed)

    def obs(self):
        return np.concatenate(self.stack)

    def _play(self, action, sticky=False, frames=FRAMESKIP):
        """`frames` frames of `action`. Returns the points, the frames changed by stickiness, and game over."""
        points, changed, over = 0.0, 0, False
        for _ in range(frames):
            a = action
            if sticky and self.sticky > 0 and self.rng.random() < self.sticky:
                a = self.last                        # this frame repeats the previous frame's action
            changed += a != action
            self.ram, reward, terminated, truncated, _ = self.env.step(a)
            self.last, self.frames, points = a, self.frames + 1, points + reward
            over = terminated or truncated
            if over:
                break
        self.score += points
        return points, changed, over

    def _serve(self):
        """FIRE serves the ball. The second FIRE is a safeguard: FIRE does nothing while the ball is in play."""
        for a in (NOOP, FIRE, FIRE):
            self._play(a)

    def _info(self, sticky):
        return dict(score=self.score, lives=self.lives, frames=self.frames, sticky=sticky)

    def snapshot(self):
        """The full state of the game and of this wrapper (without the random generator), for what-if replays."""
        return self.unwrapped.ale.cloneState(), {k: copy.copy(getattr(self, k)) for k in self.STATE}

    def restore(self, snapshot, rng):
        """Go back to a snapshot and continue with the random generator `rng` (new sticky-action noise)."""
        state, fields = snapshot
        self.unwrapped.ale.restoreState(state)
        for k, v in fields.items():
            setattr(self, k, copy.copy(v))
        self.rng = rng


class LifeLoss(gym.Wrapper):
    """Training only: a lost life ends the learner's episode, but the game goes on (the usual DeepMind and SB3
    Atari setup). It is placed outside SB3's Monitor, so the training log still has one row per full game."""

    def reset(self, **kwargs):
        if getattr(self, "game_over", True):
            self.last_obs, self.last_info = self.env.reset(**kwargs)
        self.game_over = False
        self.lives = self.last_info["lives"]
        return self.last_obs, self.last_info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.game_over = terminated or truncated
        life_lost = info["lives"] < self.lives
        self.lives, self.last_obs, self.last_info = info["lives"], obs, info
        return obs, reward, terminated or life_lost, truncated, info


def make_env(setting, render=False):
    return Breakout(render=render, **SETTINGS[setting])


def track_rule(env, rng=None):
    """Hand-written reference policy: move the paddle under the ball (NOOP while no ball is in play)."""
    if env.ram[RAM["ball_y"]] == 0:
        return NOOP
    dx = int(env.ram[RAM["ball_x"]]) - int(env.ram[RAM["paddle_x"]]) - TRACK_OFFSET
    return RIGHT if dx > 6 else LEFT if dx < -6 else NOOP


def rule(name):
    """Reference policies, as functions (env, rng) -> action. 'track' follows the ball. 'random', 'NOOP', 'LEFT'
    and 'RIGHT' ignore the game (ball-blind); they set the success milestone G."""
    if name == "track":
        return track_rule
    if name == "random":
        return lambda env, rng: int(rng.integers(4))
    action = ACTIONS.index(name)
    return lambda env, rng: action
