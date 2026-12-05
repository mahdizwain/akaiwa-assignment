"""Official evaluation: play the submission bundle through the real match
runner, inside the evaluation Docker image, against the scripted opponent.

    python evaluate_bundle.py bundles/NEPTUN --first-seed 20000 --seeds 20 --out runs/A_final/test_bundle

For every seed it plays a best-of-2 series (seats swap), so 20 seeds give 40
matches. Our agent is greedy (config sample_actions = False). For each match
it records the winner, both teams' terraform points, the step timing, and
how often our agent issued each kind of action, read from the replay: this
is the check "full use of the environment interface (verifiable from
replays)". Results go to <out>/summary.json, replays to <out>/replays/.

Needs the image:  docker build -t akaiwa-eval .   (in the akaiwa repo)
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluate import wilson

HERE = Path(__file__).resolve().parent
RULES_KIT = HERE.parent / "akaiwa" / "kits" / "rules"

# engine action codes, as written in the replays (noop is not written)
KINDS = {"move": (1, 2, 3, 4), "mine": (5,), "transfer": (6,), "build": (8, 9, 10, 11)}


def play_series(bundle: Path, seed: int, out: Path) -> list[dict]:
    """One best-of-2 series in the evaluation image; returns one record per match."""
    replays = out / "replays"
    cmd = ["docker", "run", "--rm", "--network", "none", "-m", "2g", "--cpus", "2",
           "-v", f"{bundle.resolve()}:/bot:ro",
           "-v", f"{RULES_KIT}:/rules:ro",
           "-v", f"{replays.resolve()}:/out",
           "akaiwa-eval", "/bot/main.py", "/rules/main.py",
           "--seed", str(seed), "--best-of", "2",
           "-o", f"/out/s{seed}", "--log-dir", f"/out/logs_s{seed}"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

    series = json.loads((replays / f"s{seed}_series.json").read_text())
    records = []
    for m, match in enumerate(series["matches"]):
        me = next(p for p, name in match["seats"].items() if name == "bot")   # e.g. "player_1"
        team = int(me.split("_")[1])
        replay = json.loads((replays / f"s{seed}_m{m}.json").read_text())

        counts = {kind: 0 for kind in KINDS} | {"spawn": 0}
        for step in replay["actions"]:
            ours = step.get(me, {})
            for code, _, _ in ours.get("units", {}).values():
                for kind, codes in KINDS.items():
                    if code in codes:
                        counts[kind] += 1
            counts["spawn"] += len(ours.get("spawn", []))     # habitat slots that spawn

        teams = match["teams"]
        records.append({
            "seed": seed, "match": m, "seat": team, "match_seed": match["seed"],
            "win": int(match["winner"] == team),
            "tp": teams[team]["tp"], "enemy_tp": teams[1 - team]["tp"],
            "stage": teams[team]["stage"],
            "max_step_s": match["timing"][me]["max_step_s"],
            "overage_left_s": match["timing"][me]["overage_left_s"],
            "frozen": me in match.get("frozen", {}),
            "actions": counts,
            "stderr_bytes": (replays / f"logs_s{seed}" / f"{me}.log").stat().st_size,
        })
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", help="the bundle folder (the unzipped submission)")
    ap.add_argument("--first-seed", type=int, default=20_000, help="test seeds start at 20,000")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=3, help="series run at the same time")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "replays").mkdir(parents=True, exist_ok=True)
    seeds = range(args.first_seed, args.first_seed + args.seeds)

    records = []
    with ThreadPoolExecutor(args.parallel) as pool:
        for series in pool.map(lambda s: play_series(Path(args.bundle), s, out), seeds):
            for r in series:
                a = r["actions"]
                print(f"seed {r['seed']} seat {r['seat']}: win {r['win']} | tp {r['tp']} vs "
                      f"{r['enemy_tp']} | move {a['move']} mine {a['mine']} transfer "
                      f"{a['transfer']} build {a['build']} spawn {a['spawn']} | "
                      f"max step {r['max_step_s']:.2f}s", flush=True)
            records += series

    games = len(records)
    wins = sum(r["win"] for r in records)
    low, high = wilson(wins, games)
    interface = {kind: sum(1 for r in records if r["actions"][kind] > 0)
                 for kind in ("move", "mine", "transfer", "build", "spawn")}
    summary = {
        "bundle": args.bundle, "first_seed": args.first_seed, "seeds": args.seeds,
        "games": games, "wins": wins, "win_rate": wins / games, "wilson_95": [low, high],
        "mean_tp": sum(r["tp"] for r in records) / games,
        "mean_enemy_tp": sum(r["enemy_tp"] for r in records) / games,
        "matches_with_action": interface,
        "max_step_s": max(r["max_step_s"] for r in records),
        "min_overage_left_s": min(r["overage_left_s"] for r in records),
        "frozen_matches": sum(r["frozen"] for r in records),
        "matches_with_stderr": sum(1 for r in records if r["stderr_bytes"] > 0),
        "matches": records,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wins {wins}/{games} ({100 * wins / games:.0f}%), 95% interval [{low:.2f}, {high:.2f}] | "
          f"tp {summary['mean_tp']:.0f} vs {summary['mean_enemy_tp']:.0f}")
    print(f"matches with each action: {interface} (of {games})")
    print(f"max step {summary['max_step_s']:.2f}s | min overage left {summary['min_overage_left_s']:.1f}s | "
          f"frozen {summary['frozen_matches']} | stderr in {summary['matches_with_stderr']} matches")


if __name__ == "__main__":
    main()
