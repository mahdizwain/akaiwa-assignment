"""Greedy validation curve: evaluate every checkpoint of a run.

    python evaluate_checkpoints.py runs/A_final               # 10 seeds x 2 seats each
    python evaluate_checkpoints.py runs/A_final --games 5

The training curves in log.csv come from training matches with sampled
actions. This script plays every saved checkpoint greedily, as the bundle
and the assignment's evaluation protocol do (or sampled, with --sample), on
the same validation seeds (10000+), so the curve shows how the deployable
policy improves. Writes runs/<name>/checkpoint_evals.csv, one row per checkpoint.
Use these numbers to choose a checkpoint; report the final win rate on
fresh test seeds (20000+), never on the seeds used for choosing.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from evaluate import VALIDATION_FIRST_SEED, play, wilson
from rovers.config import Config
from rovers.env import TeamEnv
from rovers.networks import build_net

FIELDS = ["step", "checkpoint", "games", "wins", "win_rate", "wilson_low", "wilson_high",
          "mean_tp", "mean_enemy_tp", "mean_margin", "mean_greenhouses", "mean_atmos",
          "mean_max_rovers"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--games", type=int, default=10, help="number of seeds")
    ap.add_argument("--first-seed", type=int, default=VALIDATION_FIRST_SEED)
    ap.add_argument("--sample", action="store_true", help="diagnostic: draw actions from the policy")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = Config.load(run_dir / "config.json")
    cfg.random_seat = False              # the seat is set per game
    cfg.opp_aggressive_frac = 0.0        # the standard RulesBot
    sample = args.sample

    device = torch.device("cpu")
    env = TeamEnv(cfg, seed=0)
    checkpoints = sorted((run_dir / "checkpoints").glob("step_*.pt"))

    out_path = run_dir / "checkpoint_evals.csv"
    with open(out_path, "w", newline="") as f:
        csv.writer(f).writerow(FIELDS)

    for path in checkpoints:
        net = build_net(cfg)
        net.load_state_dict(torch.load(path, map_location=device))
        net.eval()

        results = []
        for seed in range(args.first_seed, args.first_seed + args.games):
            for seat in (0, 1):
                torch.manual_seed(seed * 2 + seat)      # same draws for every checkpoint
                results.append(play(net, env, cfg, seed, seat, device, sample=sample))
        wins = int(sum(r["win"] for r in results))
        low, high = wilson(wins, len(results))
        mean = lambda key: float(np.mean([r[key] for r in results]))

        step = int(path.stem.split("_")[1])
        row = [step, path.name, len(results), wins, wins / len(results), low, high,
               mean("tp"), mean("enemy_tp"), mean("margin"), mean("greenhouses"), mean("atmos"),
               mean("max_rovers")]
        with open(out_path, "a", newline="") as f:
            csv.writer(f).writerow([f"{v:.4g}" if isinstance(v, float) else v for v in row])
        print(f"{path.name}: wins {wins}/{len(results)} | tp {mean('tp'):.0f} | "
              f"margin {mean('margin'):.0f} | rovers {mean('max_rovers'):.1f}", flush=True)

    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
