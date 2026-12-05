"""Evaluation against RulesBot (in-process, fast).

    python evaluate.py runs/s3_tilenet --tag greedy           # 10 seeds x 2 seats
    python evaluate.py runs/s3_tilenet --sample --tag sampled # diagnostic only
    python evaluate.py runs/A --first-seed 20000 --games 25 --tag test

Every seed is played twice, once in each seat. By default the actions are
greedy (the most likely valid action): the assignment's evaluation protocol
requires greedy inference, and the bundle plays the same way. --sample draws
the actions from the policy instead, as in training; this is a diagnostic
(the S4 test showed that greedy play can stand still while sampled play builds).
Writes runs/<name>/eval_<tag>.json and prints the win rate with a Wilson
95% interval.

The graded numbers must come from the submitted bundle; use the engine's
match runner for those (see README.md). This script is for quick checks.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from rovers.config import Config
from rovers.env import TeamEnv
from rovers.networks import build_net
from train import log_probs, to_batch

VALIDATION_FIRST_SEED = 10_000      # validation seeds; the test seeds start at 20,000


def wilson(wins: int, games: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a win rate."""
    if games == 0:
        return 0.0, 1.0
    p = wins / games
    centre = (p + z * z / (2 * games)) / (1 + z * z / games)
    half = z / (1 + z * z / games) * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return max(0.0, centre - half), min(1.0, centre + half)


def play(net, env: TeamEnv, cfg: Config, seed: int, seat: int, device,
         sample: bool = False) -> dict:
    """One full match; returns the final info.

    Greedy (most likely action) by default; with sample=True the actions are
    drawn from the policy, exactly as during training."""
    obs = env.reset(seed=seed, seat=seat)
    while True:
        with torch.no_grad():
            rover_logp, spawn_logp, _ = log_probs(net, to_batch([obs], cfg, device))

        if sample:
            choices = torch.distributions.Categorical(logits=rover_logp[0]).sample().cpu().numpy()
            spawn_choice = int(torch.distributions.Categorical(logits=spawn_logp[0]).sample())
        else:
            choices = rover_logp.argmax(-1)[0].cpu().numpy()
            spawn_choice = int(spawn_logp.argmax(-1)[0])
        obs, _, done, info = env.step(choices, spawn_choice)
        if done:
            return {**info, "seed": seed, "seat": seat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default="model.pt")
    ap.add_argument("--games", type=int, default=10, help="number of seeds")
    ap.add_argument("--first-seed", type=int, default=VALIDATION_FIRST_SEED)
    ap.add_argument("--tag", default="val")
    ap.add_argument("--sample", action="store_true",
                    help="diagnostic: draw actions from the policy instead of taking the most likely one")
    ap.add_argument("--greedy", action="store_true", help="the default; kept for old commands")
    ap.add_argument("--play-config", help="JSON of fields to override at play time, "
                                          "e.g. configs/play_rules.json (as in the bundle)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = Config.load(run_dir / "config.json")
    if args.play_config:
        cfg = cfg.with_overrides(args.play_config)
    cfg.random_seat = False              # the seat is set per game below
    cfg.opp_aggressive_frac = 0.0        # evaluate against the standard RulesBot
    sample = args.sample and not args.greedy

    device = torch.device("cpu")
    net = build_net(cfg)
    net.load_state_dict(torch.load(run_dir / args.checkpoint, map_location=device))
    net.eval()

    env = TeamEnv(cfg, seed=0)
    results = []
    for seed in range(args.first_seed, args.first_seed + args.games):
        for seat in (0, 1):
            torch.manual_seed(seed * 2 + seat)          # sampled games are reproducible
            results.append(play(net, env, cfg, seed, seat, device, sample=sample))
            r = results[-1]
            print(f"seed {seed} seat {seat}: win {int(r['win'])} | tp {r['tp']:.0f} "
                  f"vs {r['enemy_tp']:.0f} | greenhouses {r['greenhouses']} | "
                  f"atmos {r['atmos']} | rovers {r['max_rovers']} | "
                  f"transfers {r['transfer']} | spawns {r['spawns']}", flush=True)

    wins = int(sum(r["win"] for r in results))
    lo, hi = wilson(wins, len(results))
    summary = {
        "checkpoint": args.checkpoint, "mode": "sampled" if sample else "greedy",
        "play_config": args.play_config, "first_seed": args.first_seed,
        "games": len(results), "wins": wins,
        "win_rate": wins / len(results), "wilson_95": [lo, hi],
        "mean_tp": float(np.mean([r["tp"] for r in results])),
        "mean_enemy_tp": float(np.mean([r["enemy_tp"] for r in results])),
        "mean_margin": float(np.mean([r["margin"] for r in results])),
        "games_detail": results,
    }
    out = run_dir / f"eval_{args.tag}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wins {wins}/{len(results)} ({100 * wins / len(results):.0f}%), "
          f"95% interval [{lo:.2f}, {hi:.2f}] | mean margin {summary['mean_margin']:.0f} -> {out}")


if __name__ == "__main__":
    main()
