"""Rewards for training (the engine itself only scores the final rank).

BaselineReward    the PPO baseline's shaped reward (kits/ppo/wrappers.py); used by the final design
PotentialReward   potential-based shaping; tried in S5-S6.1 and rejected (no run learned to build)

Both read a snapshot of the team, taken by snapshot(encoder) after every step.
"""

from __future__ import annotations

from .constants import ATMO, GREENHOUSE, HABITAT, SOLAR


def snapshot(enc) -> dict:
    """The team quantities that the rewards need."""
    live = enc.own_live
    return {
        "cargo_ice": float(enc.own_ice[live].sum()),
        "cargo_ore": float(enc.own_ore[live].sum()),
        "water": float(enc.water),
        "metal": float(enc.metal),
        "raw_ice": float(enc.raw_ice),
        "raw_ore": float(enc.raw_ore),
        "tp": enc.tp,
        "stage": float(enc.stage),
        "counts": dict(enc.own_counts),
        "rovers": float(live.sum()),
    }


class BaselineReward:
    """r = 0.01 max(0, d cargo) + 0.02 d(water + metal)
         + 0.02 max(0, d TP - habitats) + 0.5 d stage,   plus 10 x rank reward at the end."""

    def __init__(self, cfg):
        self.win_weight = cfg.win_weight

    def reset(self, snap: dict) -> None:
        self.prev = snap

    def step(self, snap: dict, done: bool, end_reward: float) -> float:
        prev = self.prev
        cargo = snap["cargo_ice"] + snap["cargo_ore"]
        prev_cargo = prev["cargo_ice"] + prev["cargo_ore"]

        r = (0.01 * max(0.0, cargo - prev_cargo)
             + 0.02 * ((snap["water"] + snap["metal"]) - (prev["water"] + prev["metal"]))
             + 0.02 * max(0.0, snap["tp"] - prev["tp"] - prev["counts"][HABITAT])
             + 0.5 * (snap["stage"] - prev["stage"]))
        if done:
            r += self.win_weight * end_reward

        self.prev = snap
        return r


class PotentialReward:
    """r = win_weight x rank reward (at the end)
         + tp_weight x max(0, d TP - habitats)          real reward for progress
         + gamma * Phi(next state) - Phi(state)         shaping

    Phi = a (metal + water + ore/5 + ice/4)            resources, in refined units
        + b (3 habitats + 0.5 solar + 2 greenhouses + 8 atmo)   production
        + c (number of rovers)

    Ore and ice count both in cargo and in the raw stock, so mining pays at
    once, and transfer and refining are neutral. With Phi set to 0 at the
    end, the shaping only moves credit earlier: it adds up to the same total
    in every match, so on its own it cannot tell a good match from a bad one.

    The terraform term is what makes matches differ. It pays for every
    terraform point above the habitat trickle (the baseline's term), so the
    agent is rewarded for progress long before it can beat RulesBot. The S5
    and S6 tests without it (tp_weight = 0) learned nothing."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.gamma = cfg.gamma

    def potential(self, snap: dict) -> float:
        cfg, c = self.cfg, snap["counts"]
        resources = (snap["metal"] + snap["water"]
                     + (snap["cargo_ore"] + snap["raw_ore"]) / 5.0
                     + (snap["cargo_ice"] + snap["raw_ice"]) / 4.0)
        production = 3.0 * c[HABITAT] + 0.5 * c[SOLAR] + 2.0 * c[GREENHOUSE] + 8.0 * c[ATMO]
        return (cfg.pot_resources * resources
                + cfg.pot_production * production
                + cfg.pot_rovers * snap["rovers"])

    def reset(self, snap: dict) -> None:
        self.prev = snap
        self.prev_phi = self.potential(snap)

    def step(self, snap: dict, done: bool, end_reward: float) -> float:
        prev = self.prev

        # real reward: terraform points above the habitat trickle
        tp_gain = max(0.0, snap["tp"] - prev["tp"] - prev["counts"][HABITAT])
        r = self.cfg.tp_weight * tp_gain

        # shaping: the change of the potential (zero at the last step)
        phi = self.potential(snap)
        phi_next = 0.0 if (done and self.cfg.zero_potential_at_end) else phi
        r += self.gamma * phi_next - self.prev_phi

        if done:
            r += self.cfg.win_weight * end_reward

        self.prev = snap
        self.prev_phi = phi
        return r


def make_reward(cfg):
    if cfg.reward == "baseline":
        return BaselineReward(cfg)
    if cfg.reward == "potential":
        return PotentialReward(cfg)
    raise ValueError(f"unknown reward {cfg.reward!r}")
