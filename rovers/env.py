"""Training environment: one Akaiwa match, seen from our team.

Runs the engine in-process (fast, no stdio). The other seat is played by
the scripted RulesBot. Each reset draws a new seed, so every match has a
new map and new hidden parameters (domain randomization).

This file imports the akaiwa engine, so it is used for training and
evaluation only, never inside the submission bundle.
"""

from __future__ import annotations

import numpy as np
from akaiwa import AkaiwaEnv
from akaiwa.bots import RulesBot

from .actions import rover_masks, spawn_mask, translate
from .constants import (
    A_MINE, A_NOOP, A_TRANSFER, ACTION_SETS, BUILD_TYPE, MOVE_DELTAS,
)
from .encoding import Encoder
from .reward import make_reward, snapshot


class TeamEnv:
    def __init__(self, cfg, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.engine = AkaiwaEnv(num_teams=cfg.num_teams, fog=True)
        self.codes = ACTION_SETS[cfg.actions]

    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None, seat: int | None = None) -> dict:
        """Start a new match. Without arguments, the seed is random and the
        seat follows the config (player_0, or random if random_seat)."""
        cfg = self.cfg
        game_seed = int(self.rng.integers(0, 2**31 - 1)) if seed is None else seed
        raw_obs, infos = self.engine.reset(seed=game_seed)

        if seat is None:
            seat = int(self.rng.integers(cfg.num_teams)) if cfg.random_seat else 0
        self.me = seat
        self.agent = f"player_{seat}"
        self.params = infos[self.agent]["revealed_params"]

        # the opponents: RulesBot, sometimes in its beaming mode
        aggressive = bool(self.rng.random() < cfg.opp_aggressive_frac)
        self.bots = {
            name: RulesBot(name, infos[name]["revealed_params"],
                           seed=game_seed + i, aggressive=aggressive)
            for i, name in enumerate(self.engine.agents) if name != self.agent
        }

        self.encoder = Encoder(cfg, self.params, self.me)
        self.encoder.update(raw_obs[self.agent])
        self.reward_fn = make_reward(cfg)
        self.reward_fn.reset(snapshot(self.encoder))

        self.raw_obs = raw_obs
        self.seed = game_seed
        self.stats = {"return": 0.0, "decisions": 0, "invalid": 0, "spawns": 0, "rescued": 0,
                      "max_rovers": int(self.encoder.own_live.sum()),
                      "noop": 0, "move": 0, "mine": 0, "transfer": 0, "build": 0}
        return self._observe()

    def step(self, choices: np.ndarray, spawn_choice: int):
        """Apply our choices (one index per rover slot, one spawn choice).
        Returns (observation or None, reward, done, info)."""
        enc = self.encoder
        self._count_choices(choices)

        # our engine commands, then the opponents' commands
        actions, issued = translate(enc, choices, self.cfg.actions, spawn_choice, self.cfg)
        self._count_issued(issued)
        all_actions = {name: bot.act(self.raw_obs[name]) for name, bot in self.bots.items()}
        all_actions[self.agent] = actions

        raw_obs, end_rewards, terminated, truncated, _ = self.engine.step(all_actions)
        self.raw_obs = raw_obs
        done = bool(terminated[self.agent] or truncated[self.agent])

        enc.update(raw_obs[self.agent])
        reward = self.reward_fn.step(snapshot(enc), done, float(end_rewards[self.agent]))
        self.stats["return"] += reward
        self.stats["max_rovers"] = max(self.stats["max_rovers"], int(enc.own_live.sum()))

        if done:
            return None, reward, True, self._final_info(float(end_rewards[self.agent]))
        return self._observe(), reward, False, {}

    # ------------------------------------------------------------------

    def _observe(self) -> dict:
        """Everything the policy needs for one decision."""
        enc = self.encoder
        planes, scalars = enc.encode(self.raw_obs[self.agent])
        self.masks = rover_masks(enc, self.cfg.actions)
        return {
            "planes": planes,
            "scalars": scalars,
            "pos": np.maximum(enc.own_pos, 0),        # empty slots point at (0, 0)
            "live": enc.own_live.copy(),
            "amask": self.masks,                       # valid actions per rover
            "smask": spawn_mask(enc),                  # [wait, spawn]
        }

    def _count_choices(self, choices: np.ndarray) -> None:
        """Count decisions of live rovers that the mask marks as useless.
        (Logged in every run, so runs without masks show the waste.)"""
        live = np.flatnonzero(self.encoder.own_live)
        self.stats["decisions"] += len(live)
        if self.cfg.stuck_turns:            # decisions taken by the stuck-breaker
            self.stats["rescued"] += int((self.encoder.idle_turns[live] >= self.cfg.stuck_turns).sum())
        self.stats["invalid"] += int((~self.masks[live, choices[live]]).sum())

    def _count_issued(self, issued: dict) -> None:
        for slot, code in issued.items():
            if slot == "spawn":
                self.stats["spawns"] += 1
            elif code == A_NOOP:
                self.stats["noop"] += 1
            elif code in MOVE_DELTAS:
                self.stats["move"] += 1
            elif code == A_MINE:
                self.stats["mine"] += 1
            elif code == A_TRANSFER:
                self.stats["transfer"] += 1
            elif code in BUILD_TYPE:
                self.stats["build"] += 1

    def _final_info(self, end_reward: float) -> dict:
        enc = self.encoder
        counts = enc.own_counts
        return {
            **self.stats,
            "seed": self.seed,
            "seat": self.me,
            "steps": self.engine.state.step,
            "win": float(end_reward >= 1.0),
            "tp": enc.tp,
            "enemy_tp": enc.enemy_tp,
            "margin": enc.tp - enc.enemy_tp,
            "stage": enc.stage,
            "greenhouses": counts[2], "atmos": counts[3],
            "solars": counts[1], "habitats": counts[0],
            "invalid_share": self.stats["invalid"] / max(1, self.stats["decisions"]),
        }
