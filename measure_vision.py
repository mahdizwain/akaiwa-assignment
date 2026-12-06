"""How much does the map memory add to what the agent sees right now?

    python measure_vision.py runs/A_final --play-config configs/play_rules.json

Plays the run's agent greedily against RulesBot on validation seeds. At every
step it records how much of the map is visible and how much the memory knows.
For every live rover it also compares the path distance to the nearest ice or
ore on the memory map with the distance using only the tiles visible now.
If the two are almost always equal, the memory rarely changes what a rover
should do next (this explains the result of the memory ablation, run B).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate import VALIDATION_FIRST_SEED
from rovers.config import Config
from rovers.constants import CRATER, ICE, ORE, UNSEEN
from rovers.encoding import torus_bfs
from rovers.env import TeamEnv
from rovers.networks import build_net
from train import log_probs, to_batch


def measure_step(enc, totals: dict) -> None:
    """Add one step's numbers to the totals."""
    totals["visible"].append(enc.visible.mean())
    totals["known"].append((enc.terrain != UNSEEN).mean())

    passable = (enc.terrain != CRATER) & ~enc.blocked
    in_memory = (enc.terrain == ICE) | (enc.terrain == ORE)
    in_view = in_memory & enc.visible
    if not in_memory.any():
        return
    dist_memory = torus_bfs(in_memory, passable)
    dist_view = torus_bfs(in_view, passable) if in_view.any() else None

    for slot in np.flatnonzero(enc.own_live):
        x, y = enc.own_pos[slot]
        totals["rover_steps"] += 1
        if dist_view is None:
            totals["none_in_view"] += 1
        elif dist_view[x, y] == dist_memory[x, y]:
            totals["same"] += 1
        else:
            totals["memory_closer"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--games", type=int, default=4, help="number of seeds (both seats each)")
    ap.add_argument("--play-config", help="JSON of fields to override at play time")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = Config.load(run_dir / "config.json")
    if args.play_config:
        cfg = cfg.with_overrides(args.play_config)
    cfg.random_seat = False
    cfg.opp_aggressive_frac = 0.0

    device = torch.device("cpu")
    net = build_net(cfg)
    net.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    net.eval()

    env = TeamEnv(cfg, seed=0)
    totals = {"visible": [], "known": [], "rover_steps": 0,
              "same": 0, "memory_closer": 0, "none_in_view": 0}

    for seed in range(VALIDATION_FIRST_SEED, VALIDATION_FIRST_SEED + args.games):
        for seat in (0, 1):
            obs = env.reset(seed=seed, seat=seat)
            done = False
            while not done:
                measure_step(env.encoder, totals)
                with torch.no_grad():
                    rover_logp, spawn_logp, _ = log_probs(net, to_batch([obs], cfg, device))
                choices = rover_logp.argmax(-1)[0].cpu().numpy()      # greedy
                obs, _, done, info = env.step(choices, int(spawn_logp.argmax(-1)[0]))
            print(f"seed {seed} seat {seat}: win {int(info['win'])} | tp {info['tp']:.0f}", flush=True)

    n = totals["rover_steps"]
    print(f"visible now: {100 * np.mean(totals['visible']):.0f}% of the map | "
          f"known in memory: {100 * np.mean(totals['known']):.0f}%")
    print(f"{n} rover-steps: nearest ice/ore at the same distance with or without memory "
          f"{100 * totals['same'] / n:.0f}% | memory knows a closer one "
          f"{100 * totals['memory_closer'] / n:.0f}% | none in view {100 * totals['none_in_view'] / n:.0f}%")


if __name__ == "__main__":
    main()
