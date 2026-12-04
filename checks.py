"""Sanity checks to run before training.

    python checks.py

1. memory  : every remembered terrain tile equals the true terrain
2. masks   : actions allowed by the mask really have an effect in the engine,
             and without masks a large share of random actions do nothing
3. speed   : how many steps per second the game plus our encoding runs
"""

from __future__ import annotations

import time

import numpy as np

from rovers.config import Config
from rovers.constants import ACTION_SETS, BUILD_TYPE, A_MINE, A_TRANSFER, UNSEEN
from rovers.env import TeamEnv


def random_choices(rng, masks: np.ndarray, use_masks: bool) -> np.ndarray:
    """One random action per slot, among the valid ones if use_masks."""
    choices = np.zeros(len(masks), dtype=np.int64)
    for slot, row in enumerate(masks):
        options = np.flatnonzero(row) if use_masks else np.arange(len(row))
        choices[slot] = rng.choice(options)
    return choices


def check_memory(cfg: Config, games: int = 3) -> None:
    print("1. memory check")
    rng = np.random.default_rng(0)
    for g in range(games):
        env = TeamEnv(cfg, seed=g)
        obs = env.reset(seed=500 + g)
        true_terrain = env.engine.state.terrain            # the engine's hidden truth
        wrong, known = 0, []
        for _ in range(300):
            obs, _, done, _ = env.step(random_choices(rng, obs["amask"], True), 1)
            if done:
                break
            memory = env.encoder.terrain
            seen = memory != UNSEEN
            wrong += int((memory[seen] != true_terrain[seen]).sum())
            known.append(seen.mean())
        print(f"   game {g}: wrong tiles {wrong}, known after 300 steps {known[-1]:.0%}")
        assert wrong == 0, "memory disagrees with the true terrain"


def check_masks(cfg: Config, steps: int = 2000) -> None:
    print("2. mask check (random policy)")
    rng = np.random.default_rng(1)
    codes = ACTION_SETS[cfg.actions]

    # with masks: does every allowed mine / transfer / build / spawn take effect?
    # To test builds and spawns, this test (only) tops up the team's metal
    # and water and sets stage 3 directly in the engine state every step.
    env = TeamEnv(cfg, seed=7)
    obs = env.reset(seed=700)
    tried = {"mine": 0, "transfer": 0, "build": 0, "spawn": 0}
    worked = {"mine": 0, "transfer": 0, "build": 0, "spawn": 0}
    for _ in range(steps):
        team = env.engine.state.teams[env.me]
        team.metal, team.water, team.stage = 1000, 1000, 3

        enc = env.encoder
        choices = random_choices(rng, obs["amask"], True)
        before_cargo = enc.own_ice + enc.own_ore
        before_buildings = sum(enc.own_counts.values())
        before_rovers = int(enc.own_live.sum())
        before_builds, before_spawns = env.stats["build"], env.stats["spawns"]
        live = np.flatnonzero(enc.own_live)
        chosen = {s: codes[choices[s]] for s in live}

        obs, _, done, _ = env.step(choices, 1)
        if done:
            obs = env.reset()
            continue
        after = env.encoder
        builds = env.stats["build"] - before_builds
        tried["build"] += builds
        worked["build"] += max(0, sum(after.own_counts.values()) - before_buildings)
        spawns = env.stats["spawns"] - before_spawns
        tried["spawn"] += spawns
        worked["spawn"] += int(spawns > 0 and after.own_live.sum() > before_rovers)
        for s, code in chosen.items():
            if not after.own_live[s]:
                continue
            cargo_now = after.own_ice[s] + after.own_ore[s]
            if code == A_MINE:
                tried["mine"] += 1
                worked["mine"] += int(cargo_now > before_cargo[s])
            elif code == A_TRANSFER:
                tried["transfer"] += 1
                worked["transfer"] += int(cargo_now == 0)
    for key in tried:
        share = worked[key] / max(1, tried[key])
        print(f"   {key:8s}: allowed {tried[key]:5d} times, took effect {share:.0%}")

    # without masks: what share of random actions does nothing?
    env = TeamEnv(cfg, seed=8)
    obs = env.reset(seed=800)
    for _ in range(steps):
        obs, _, done, info = env.step(random_choices(rng, obs["amask"], False), 0)
        if done:
            break
    share = env.stats["invalid"] / max(1, env.stats["decisions"])
    print(f"   without masks, useless random actions: {share:.0%}")


def check_speed(cfg: Config, steps: int = 3000) -> None:
    print(f"3. speed ({cfg.obs} encoding, random masked actions, one game)")
    rng = np.random.default_rng(2)
    env = TeamEnv(cfg, seed=9)
    obs = env.reset(seed=900)
    start = time.time()
    for _ in range(steps):
        obs, _, done, _ = env.step(random_choices(rng, obs["amask"], True), 1)
        if done:
            obs = env.reset()
    print(f"   {steps / (time.time() - start):.0f} steps per second")


if __name__ == "__main__":
    full = Config(obs="full", actions="full11", masks=True, spawn="learned")
    check_memory(full)
    check_masks(full)
    check_speed(Config(obs="base12"))
    check_speed(full)
