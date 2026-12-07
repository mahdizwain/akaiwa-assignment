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
| `make_bundle.py` | builds the submission zip from a run (optionally with play-time rules) |
| `evaluate_bundle.py` | official evaluation: plays the bundle in the evaluation Docker image against `kits/rules`, reads wins, TP and action counts from the replays |
| `checks.py` | sanity checks: memory, masks, speed |
| `make_figures.py` | every figure for the report and slides, from the logs in `runs/` (writes `figures/*.png`) |
| `measure_vision.py` | how much the map memory knows beyond the current view (explains ablation B) |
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
| `play_rules.json` | not a run: the play-time rules added to the submitted agent (movement scaffolding, no idling, stuck-breaker, scripted spawning) |
| `A_final` | the full design (adds 11 actions, learned spawning, 16 games, 8M steps; baseline reward). Learns in training, but greedy play is stuck (one greenhouse, no spawning) at every checkpoint; kept for reference |
| `A1_continue_lowent` | continuation of `A_final` from its 4.25M checkpoint: 1.5M more steps with the entropy weight falling from 0.01 to 0, so that greedy play follows the learned strategy |
| `s7_scaffold_1M` | S6.2 with scripted spawning (the baseline's rule) and movement scaffolding (no move onto a teammate, no move straight back), against greedy play getting stuck in loops |
| `s7_1_safety_1M` | S7 plus two safety rules: no "do nothing" while another action is valid, and a scripted stuck-breaker (a rover whose cargo has not changed for 30 turns goes to unload, mine, or the nearest ice/ore until its cargo changes) |
| `baseline_shipped` | not a config: the course's `kits/ppo` (copy in `ppo/`) trained with its defaults for 2M steps, played as shipped (the reference the assignment names) |
| `C_baseline_8M` | the baseline's design for 8M steps in this code base (comparison; also played with the rules, `play_rules_masks.json`) |
| `B_no_memory` | `A_final` without the map memory: the memory ablation |
| `D_slotnet` | `A_final` with the baseline's network (SlotNet): the network ablation |
| `play_rules_nomem.json` | not a run: the play rules plus memory off, to play A's weights without memory |

## Results on the test seeds

Official protocol (`evaluate_bundle.py`): test seeds 20000-20019, both seats, 40 matches per agent,
greedy, in the evaluation Docker image against `kits/rules`. Summaries in `runs/<run>/test_bundle*/summary.json`.

| Agent | Play rules | Wins (95% Wilson) | Mean TP vs opponent |
|---|---|---|---|
| `baseline_shipped` | no (as shipped) | 0/40 [0.00, 0.09] | 1,354 vs 8,324 |
| `C_baseline_8M` | no | 0/40 [0.00, 0.09] | 1,399 vs 8,350 |
| `C_baseline_8M` | yes | 1/40 [0.00, 0.13] | 1,667 vs 8,380 |
| `A_final` | no | 1/40 [0.00, 0.13] | 2,731 vs 8,356 |
| **`A_final` (submitted)** | **yes** | **38/40 [0.83, 0.99]** | **15,158 vs 8,311** |
| `B_no_memory` | yes | 40/40 [0.91, 1.00] | 14,336 vs 8,328 |
| `D_slotnet` | yes | 29/40 [0.57, 0.84] | 11,840 vs 7,241 |

Paired with A (same seed and seat; exact sign test on the matches only one of the two won,
and a 95% t-interval for A's TP minus the other's):

| Comparison | Only A won / only other won | p | TP difference |
|---|---|---|---|
| A vs D (network) | 10 / 1 | 0.012 | +3,318 [1,445, 5,192] |
| A vs B (memory) | 0 / 2 | 0.5 | +822 [-562, 2,207] |
| A vs C with rules | 37 / 0 | 1.5e-11 | +13,491 [12,002, 14,980] |
| A vs shipped baseline | 38 / 0 | 7.3e-12 | +13,804 [12,246, 15,362] |

```bash
python make_bundle.py runs/D_slotnet --name D_slotnet_rules --play-config configs/play_rules.json
python evaluate_bundle.py bundles/D_slotnet_rules --first-seed 20000 --seeds 20 --out runs/D_slotnet/test_bundle
python measure_vision.py runs/A_final --play-config configs/play_rules.json          # memory vs current view
python evaluate.py runs/A_final --games 10 --play-config configs/play_rules_nomem.json --tag swap_nomem_rules
```

## Environment

Python 3.12.16 with `torch==2.15.0` and `numpy==2.5.5` (`requirements.txt`), and the akaiwa engine
from its repository at commit `a8b892b` (`pip install -e ../akaiwa`). The evaluation Docker image
has the same Python, torch (CPU build) and numpy versions.

Training is seeded (`seed` in the config: torch, numpy, every game's map and the opponent).
Re-running a config on the same hardware and versions reproduces `log.csv` and `episodes.csv`
exactly, except the speed column: checked for run A's first 32,768 steps on Apple Silicon (`mps`),
and for repeated short runs on `mps` and on `cpu`. A different device or library version gives
slightly different numbers from the first update on, so results then match statistically, not
line by line.

## Commands

```bash
source ../.venv/bin/activate
python checks.py                                   # before training
python train.py configs/A_final.json               # long run (caffeinate -i, and keep the lid open)
python evaluate.py runs/A_final --tag greedy       # quick validation, seeds 10000+, greedy (the required protocol)
python evaluate.py runs/A_final --sample --tag sampled  # diagnostic: actions drawn from the policy
python evaluate_checkpoints.py runs/A_final        # greedy validation curve over checkpoints
python evaluate.py runs/A_final --play-config configs/play_rules.json --tag rules   # with the play-time rules
```

The submission: run A's final weights plus the play-time rules.

```bash
python make_bundle.py runs/A_final --name NEPTUN --play-config configs/play_rules.json   # bundles/NEPTUN.zip
docker build -t akaiwa-eval ../akaiwa                                                    # once
docker run --rm --network none -m 2g --cpus 2 -v "$PWD/bundles/NEPTUN.zip:/sub.zip:ro" akaiwa-eval validate /sub.zip
python evaluate_bundle.py bundles/NEPTUN --first-seed 20000 --seeds 20 --out runs/A_final/test_bundle
```

`evaluate_bundle.py` is the graded protocol: fresh test seeds (20000+), both seats, greedy, the real
match runner in the evaluation image. Replays go to `runs/A_final/test_bundle/replays/` (not committed).

Evaluation files: `eval_greedy.json` (most likely action: the required protocol, and how the bundle
plays) and `eval_sampled.json` (actions drawn from the policy: a diagnostic). For S0-S6, `eval_val.json` is the original greedy evaluation used in the S0-S3 report.
