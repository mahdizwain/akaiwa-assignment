# Akaiwa agent (Assignment 2)

A learned team agent for Akaiwa, trained with PPO against the scripted RulesBot.

## Layout

| Path | What it is |
|---|---|
| `ppo/` | the unchanged PPO baseline from `akaiwa/kits/ppo`, kept for reference |
| `rovers/` | the agent package: encoding and memory, masks, networks, reward, environment |
| `train.py` | training entry point: `python train.py configs/<name>.json` |
| `evaluate.py` | quick greedy evaluation against RulesBot (in-process) |
| `evaluate_checkpoints.py` | greedy validation curve: evaluates every checkpoint of a run |
| `make_bundle.py` | builds the submission zip from a run |
| `checks.py` | sanity checks: memory, masks, speed |
| `configs/` | one JSON file per run; every design decision is a field |
| `bundle_files/` | `agent.py` of the bundle, and unmodified `main.py` / `kit.py` of the starter kit |
| `runs/<name>/` | per run: `config.json`, `meta.json` (commit, dirty flag), `log.csv` (per update), `episodes.csv` (per match), `model.pt`, `checkpoints/` (every 250k steps and the final step), evaluations |

## Runs

| Config | Purpose |
|---|---|
| `s0_baseline` | the baseline's design in this code base (reference for S1-S3) |
| `s1_memory` | + new observation with map memory |
| `s2_masks` | + invalid-action masks |
| `s3_tilenet` | + fully convolutional network, per-rover PPO clipping |
| `s4_spawn` | + learned spawning |
| `s5_reward` | + potential reward **without** the terraform term (failed: no learning signal; kept for reference) |
| `s6_final_1M` | the full first design at 1M steps (failed for the same reason; kept for reference) |
| `s5_1_reward_tp` | S5 with the terraform term restored (`tp_weight` 0.02) |
| `s6_1_final_1M` | S6 with the terraform term restored (also failed; kept for reference) |
| `s6_2_final_1M` | the full design with the baseline reward: `A_final` at 1M steps |
| `A_final` | the full design (adds 11 actions, learned spawning, 16 games, 8M steps; baseline reward). Learns in training, but greedy play is stuck (one greenhouse, no spawning) at every checkpoint; kept for reference |
| `A1_continue_lowent` | continuation of `A_final` from its 4.25M checkpoint: 1.5M more steps with the entropy weight falling from 0.01 to 0, so that greedy play follows the learned strategy |
| `s7_scaffold_1M` | S6.2 with scripted spawning (the baseline's rule) and movement scaffolding (no move onto a teammate, no move straight back), against greedy play getting stuck in loops |
| `s7_1_safety_1M` | S7 plus two safety rules: no "do nothing" while another action is valid, and a scripted stuck-breaker (a rover whose cargo has not changed for 30 turns goes to unload, mine, or the nearest ice/ore until its cargo changes) |
| `B_no_memory` | `A_final` without the map memory (the ablation) |
| `C_baseline_8M` | the baseline's design for 8M steps (comparison) |

## Commands

```bash
source ../.venv/bin/activate
python checks.py                                   # before training
python train.py configs/A_final.json               # long run (caffeinate -i, and keep the lid open)
python evaluate.py runs/A_final --tag greedy       # quick validation, seeds 10000+, greedy (the required protocol)
python evaluate.py runs/A_final --sample --tag sampled  # diagnostic: actions drawn from the policy
python evaluate_checkpoints.py runs/A_final        # greedy validation curve over checkpoints
python make_bundle.py runs/A_final --name NEPTUN    # bundles/NEPTUN.zip
akaiwa validate bundles/NEPTUN.zip
```

Graded evaluation: run the bundle with the engine's match runner on fresh test seeds (20000+), both seats:

```bash
akaiwa bundles/NEPTUN/main.py ../akaiwa/kits/rules/main.py --seed 20000 --best-of 2 -o replays/test_20000
```

Evaluation files: `eval_greedy.json` (most likely action: the required protocol, and how the bundle
plays) and `eval_sampled.json` (actions drawn from the policy: a diagnostic). For S0-S6, `eval_val.json` is the original greedy evaluation used in the S0-S3 report.
