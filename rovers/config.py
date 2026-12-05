"""Run configuration: every design decision is one field, so that the test
runs (S0-S6.2), the final run and the ablation differ only in their JSON file.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    name: str = "run"
    seed: int = 0

    # --- training budget and PPO --------------------------------------
    total_steps: int = 1_000_000      # environment steps (summed over games)
    num_envs: int = 8                 # parallel games
    num_steps: int = 256              # rollout length per game
    lr: float = 2.5e-4
    lr_decay: bool = False            # linear decay to 0 over the run
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 3
    minibatches: int = 8
    ent_coef: float = 0.01
    ent_coef_end: float | None = None # if set, the entropy weight falls linearly
                                      # from ent_coef to this value over the run
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    init_checkpoint: str = ""         # if set, start from these weights instead of
                                      # a fresh network (a continuation run)
    loss: str = "team"                # "team": one ratio over all slots (baseline)
                                      # "rover": one clipped ratio per live rover

    # --- observation ----------------------------------------------------
    obs: str = "base12"               # "base12": baseline planes, "full": 31 planes
    memory: bool = True               # keep map memory across steps (obs=full)
    symmetry: bool = True             # fill terrain memory by 4-fold symmetry
    dist_helper: bool = True          # plane: path distance to own habitat

    # --- actions ----------------------------------------------------------
    actions: str = "base10"           # "base10" (baseline) or "full11" (+habitat)
    masks: bool = False               # apply invalid-action masks to the policy
    move_scaffold: bool = False       # movement scaffolding (needs masks): no move onto
                                      # a teammate, no move straight back
    no_idle: bool = False             # (needs masks) "do nothing" only when a rover
                                      # has no other valid action
    stuck_turns: int = 0              # stuck-breaker, 0 = off: a rover whose cargo has
                                      # not changed for this many turns follows a
                                      # scripted rule until it mines or unloads
    spawn: str = "scripted"           # "scripted" (baseline rule) or "learned"
    spawn_target: int = 8             # scripted rule: spawn while fewer rovers

    # --- network -----------------------------------------------------------
    net: str = "slot"                 # "slot": baseline CNN + 16 slot heads
                                      # "tile": half-res fully convolutional
    channels: int = 32
    blocks: int = 4

    # --- reward --------------------------------------------------------------
    reward: str = "baseline"          # "baseline" or "potential"
    win_weight: float = 10.0
    pot_resources: float = 0.01       # a: per unit of metal/water (ore/5, ice/4)
    pot_production: float = 0.3       # b: per production point
    pot_rovers: float = 0.2           # c: per own rover
    zero_potential_at_end: bool = True
    tp_weight: float = 0.0            # per terraform point above the habitat
                                      # trickle (0 in the failed S5/S6 tests)

    # --- play (the submitted bundle) -----------------------------------------
    sample_actions: bool = False      # False: most likely action (greedy), as the
                                      # assignment's evaluation protocol requires;
                                      # True: draw from the policy, as in training

    # --- opponents and seats -------------------------------------------------
    num_teams: int = 2
    random_seat: bool = False         # train in a random seat (player_0/1)
    opp_aggressive_frac: float = 0.0  # share of games with a beaming RulesBot

    # --- bookkeeping -----------------------------------------------------------
    ckpt_every: int = 250_000
    device: str = "auto"              # "auto" = mps if available, else cpu

    @staticmethod
    def load(path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text())
        known = {f.name for f in dataclasses.fields(Config)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return Config(**data)

    def with_overrides(self, path: str | Path) -> "Config":
        """A copy with some fields replaced from a JSON file, e.g. the
        play-time rules (configs/play_rules.json) added to a trained run."""
        data = json.loads(Path(path).read_text())
        known = {f.name for f in dataclasses.fields(Config)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return dataclasses.replace(self, **data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n")
