"""Make every figure for the report and the slides, from the logged runs.

    python make_figures.py              # writes figures/*.png

Reads only files that are already in runs/ (training logs, checkpoint
evaluations, validation and test evaluations); it trains and plays nothing.

Figures:
  01  learning curves: shaped return and terraform points (the required curves)
  02  training win rate and TP margin against RulesBot
  03  training behaviour: buildings, rovers and actions per match
  04  PPO diagnostics: entropy, KL, clipping, value fit, losses, speed
  05  test-seed win rates with 95% Wilson intervals (all agents)
  06  test-seed terraform points per match (all agents)
  07  paired TP differences: A minus each other agent, match by match
  08  network design x play-time rules (the 2x2 table)
  09  greedy failure: training TP against greedy validation TP over checkpoints
  10  greedy validation win rate over checkpoints (A, A1, S7, S7.1)
  11  the short test runs S0-S7.1: training TP and greedy validation result
  12  use of the action interface in the official test replays
  13  the memory: A with and without memory (play time), and B against A (test)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                   # files only, no window
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "figures"

# ----------------------------------------------------------------------
# style: one fixed colour per agent (validated categorical palette, fixed order)
# ----------------------------------------------------------------------

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GREY, TEXT, GRID = "#9c9c9c", "#191919", "#e6e6e6"

AGENTS = {   # run folder -> (label, colour); the order is the legend order
    "A_final":          ("A: our design (submitted)", BLUE),
    "D_slotnet":        ("D: A with the baseline's network", ORANGE),
    "B_no_memory":      ("B: A without memory", AQUA),
    "C_baseline_8M":    ("C: baseline design, 8M steps", YELLOW),
    "baseline_shipped": ("Shipped baseline (kits/ppo, 2M)", MAGENTA),
}
LONG_RUNS = ["A_final", "D_slotnet", "B_no_memory", "C_baseline_8M"]   # same log format

A1_START = 4_251_648          # A1 continues A from this checkpoint
SMOOTH_STEPS = 250_000        # width of the moving average on training curves

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": GREY, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "legend.frameon": False,
})


# ----------------------------------------------------------------------
# reading the data
# ----------------------------------------------------------------------

def read_csv(path: Path) -> dict[str, np.ndarray]:
    """A csv file as columns of floats (empty cells and 'nan' become NaN)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    columns = {}
    for key in rows[0]:
        values = []
        for row in rows:
            try:
                values.append(float(row[key]))
            except (TypeError, ValueError):
                values.append(np.nan)
        columns[key] = np.array(values)
    return columns


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def test_matches(folder: str) -> list[dict]:
    """The 40 official test matches of one evaluation, sorted by seed and seat."""
    summary = read_json(RUNS / folder / "summary.json")
    return sorted(summary["matches"], key=lambda m: (m["seed"], m["seat"]))


def smooth(steps: np.ndarray, values: np.ndarray, width: int = SMOOTH_STEPS):
    """Moving average over a window of `width` environment steps, centred.
    Rows without a finished match (NaN) are skipped."""
    keep = ~np.isnan(values)
    steps, values = steps[keep], values[keep]
    if len(steps) < 2:
        return steps, values
    per_row = np.median(np.diff(steps))
    n = max(1, int(round(width / per_row)))
    kernel = np.ones(n)
    total = np.convolve(values, kernel, mode="same")
    count = np.convolve(np.ones_like(values), kernel, mode="same")
    return steps, total / count


def millions(ax):
    """Label the x axis in millions of environment steps."""
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:g}M"))
    ax.set_xlabel("environment steps")


def thousands(ax):
    """Label the y axis as 0, 5K, 10K ... when it reaches 10,000."""
    if ax.get_ylim()[1] >= 10_000:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y / 1e3:g}K"))


def save(fig, name: str):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT.relative_to(HERE) / name)


def wilson(wins: int, games: int, z: float = 1.96) -> tuple[float, float]:
    p = wins / games
    centre = (p + z * z / (2 * games)) / (1 + z * z / games)
    half = z / (1 + z * z / games) * np.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return max(0.0, centre - half), min(1.0, centre + half)


def bottom_legend(fig, ax, note: str):
    """One legend for all panels, under the figure, with a short note."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(labels),
               fontsize=9)
    fig.text(0.5, -0.07, note, ha="center", fontsize=8)


def end_label(ax, x, y, text):
    """A small direct label at the end of a line (text in the text colour)."""
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=TEXT)


# ----------------------------------------------------------------------
# 01-04: training curves
# ----------------------------------------------------------------------

def fig_learning_curves():
    """The required curves: shaped return and TP over environment steps."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for run, (label, colour) in AGENTS.items():
        log = read_csv(RUNS / run / "log.csv")
        steps = log["global_step"]
        for ax, key in zip(axes, ("ep_return", "ep_tp")):
            raw = log[key]
            keep = ~np.isnan(raw)
            ax.plot(steps[keep], raw[keep], color=colour, alpha=0.15, linewidth=0.8)
            x, y = smooth(steps, raw)
            ax.plot(x, y, color=colour, label=label)

    axes[0].set_title("Shaped return per match (training, sampled actions)")
    axes[0].set_ylabel("return per match")
    axes[1].set_title("Terraform points per match (training, sampled actions)")
    axes[1].set_ylabel("terraform points (TP)")
    axes[1].axhline(1024, color=GREY, linewidth=1)
    for ax in axes:
        millions(ax)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.text(0.01, -0.09, "All runs use the baseline's reward. Faint: per update; solid: moving average "
             f"over {SMOOTH_STEPS // 1000}k steps. The shipped baseline logs its own 20-match running mean.\n"
             "Grey line: 1,024 TP, the score of a team that builds nothing.",
             fontsize=8, color=TEXT)
    save(fig, "01_learning_curves.png")


def fig_training_outcome():
    """Win rate and TP margin against RulesBot during training."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for run in LONG_RUNS:
        label, colour = AGENTS[run]
        log = read_csv(RUNS / run / "log.csv")
        for ax, key in zip(axes, ("ep_win", "ep_margin")):
            x, y = smooth(log["global_step"], log[key])
            ax.plot(x, y, color=colour, label=label)
    axes[0].set_title("Win rate against RulesBot (training, sampled actions)")
    axes[0].set_ylabel("share of matches won")
    axes[1].set_title("TP margin: ours minus RulesBot's (training)")
    axes[1].set_ylabel("TP margin")
    axes[1].axhline(0, color=GREY, linewidth=1)
    for ax in axes:
        millions(ax)
    axes[0].legend(loc="upper left", fontsize=8)
    save(fig, "02_training_win_and_margin.png")


def fig_training_behaviour():
    """What the team does per match during training."""
    panels = [("ep_greenhouses", "greenhouses built"), ("ep_noop", "do-nothing commands"),
              ("ep_max_rovers", "most rovers alive"), ("ep_spawns", "rovers spawned"),
              ("ep_mine", "mine actions"), ("ep_transfer", "transfers (deliveries)"),
              ("ep_build", "build actions"), ("ep_invalid_share", "share of useless choices")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, (key, title) in zip(axes.flat, panels):
        for run in LONG_RUNS:
            label, colour = AGENTS[run]
            log = read_csv(RUNS / run / "log.csv")
            x, y = smooth(log["global_step"], log[key])
            ax.plot(x, y, color=colour, label=label)
        ax.set_title(title)
        millions(ax)
    fig.suptitle("Behaviour per match during training (moving averages)", y=1.0)
    fig.tight_layout()
    bottom_legend(fig, axes[0, 0],
                  "Action counts are commands sent. C has no masks, so about half of its commands have "
                  "no effect (last panel). No run built an atmosphere processor.")
    save(fig, "03_training_behaviour.png")


def fig_ppo_diagnostics():
    """The PPO health signals of the long runs."""
    panels = [("entropy", "policy entropy"), ("approx_kl", "approximate KL"),
              ("clip_frac", "clipped fraction"), ("explained_var", "explained variance (critic)"),
              ("v_loss", "value loss"), ("pg_loss", "policy loss"),
              ("lr", "learning rate"), ("sps", "speed (steps per second)")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, (key, title) in zip(axes.flat, panels):
        for run in LONG_RUNS:
            label, colour = AGENTS[run]
            log = read_csv(RUNS / run / "log.csv")
            x, y = smooth(log["global_step"], log[key])
            ax.plot(x, y, color=colour, label=label)
        ax.set_title(title)
        millions(ax)
    axes[0, 0].set_yscale("log")
    axes[1, 0].set_yscale("log")
    fig.suptitle("PPO diagnostics per update (moving averages)", y=1.0)
    fig.tight_layout()
    bottom_legend(fig, axes[0, 0],
                  "Entropy: C (one ratio per team) sums it over 16 slots, the others average it over live "
                  "rovers. A, B and D share the learning-rate schedule (one line). Log scale: entropy, value loss.")
    save(fig, "04_ppo_diagnostics.png")


# ----------------------------------------------------------------------
# 05-08: official results on the test seeds
# ----------------------------------------------------------------------

TESTS = [   # (label, folder with summary.json, played with the rules?, colour)
    ("A: our design (submitted)", "A_final/test_bundle", True, BLUE),
    ("B: A without memory", "B_no_memory/test_bundle", True, AQUA),
    ("D: A with the baseline's network", "D_slotnet/test_bundle", True, ORANGE),
    ("C: baseline design, 8M", "C_baseline_8M/test_bundle_rules", True, YELLOW),
    ("A: our design", "A_final/test_bundle_norules", False, BLUE),
    ("C: baseline design, 8M", "C_baseline_8M/test_bundle", False, YELLOW),
    ("Shipped baseline (kits/ppo, 2M)", "baseline_shipped/test_bundle", False, MAGENTA),
]


def fig_test_win_rates():
    """Wins out of 40 with Wilson intervals; hollow marks: no play-time rules."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, (label, folder, rules, colour) in enumerate(TESTS):
        matches = test_matches(folder)
        wins, games = sum(m["win"] for m in matches), len(matches)
        low, high = wilson(wins, games)
        y = len(TESTS) - 1 - i
        ax.plot([low, high], [y, y], color=colour, linewidth=2)
        ax.plot(wins / games, y, "o", markersize=9, color=colour,
                markerfacecolor=colour if rules else "white", markeredgewidth=2)
        ax.annotate(f"{wins}/{games}", (high, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.set_yticks(range(len(TESTS)))
    ax.set_yticklabels([f"{t[0]}  ({'rules' if t[2] else 'no rules'})" for t in reversed(TESTS)])
    ax.set_xlim(0, 1.13)
    ax.axvline(0.5, color=GREY, linewidth=1)
    ax.set_xlabel("win rate against kits/rules (95% Wilson interval)")
    ax.set_title("Official evaluation: test seeds 20000-20019, both seats, greedy, 40 matches each")
    ax.grid(axis="y", visible=False)
    ax.plot([], [], "o", color=GREY, label="with the play-time rules")
    ax.plot([], [], "o", color=GREY, markerfacecolor="white", markeredgewidth=2, label="without")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "05_test_win_rates.png")


def fig_test_tp():
    """TP per match for every agent, with RulesBot's mean TP as a grey bar."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    rng = np.random.default_rng(0)                       # jitter only, for visibility
    for i, (label, folder, rules, colour) in enumerate(TESTS):
        matches = test_matches(folder)
        tp = np.array([m["tp"] for m in matches])
        enemy = np.mean([m["enemy_tp"] for m in matches])
        y = len(TESTS) - 1 - i
        ax.scatter(tp, y + rng.uniform(-0.18, 0.18, len(tp)), s=14, color=colour, alpha=0.7,
                   linewidths=0)
        ax.plot([tp.mean()] * 2, [y - 0.3, y + 0.3], color=TEXT, linewidth=2)
        ax.plot([enemy] * 2, [y - 0.3, y + 0.3], color=GREY, linewidth=2)
    ax.set_yticks(range(len(TESTS)))
    ax.set_yticklabels([f"{t[0]}  ({'rules' if t[2] else 'no rules'})" for t in reversed(TESTS)])
    ax.set_xlabel("terraform points at the end of the match")
    ax.set_title("Terraform points per test match (dots), our mean (black) and RulesBot's mean (grey)")
    ax.grid(axis="y", visible=False)
    thousands(ax)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:g}K"))
    save(fig, "06_test_tp_per_match.png")


def fig_paired_differences():
    """A's TP minus the other agent's TP in the same match (same seed and seat)."""
    a = test_matches("A_final/test_bundle")
    others = [("B: no memory", "B_no_memory/test_bundle", AQUA),
              ("D: baseline network", "D_slotnet/test_bundle", ORANGE),
              ("C with the rules", "C_baseline_8M/test_bundle_rules", YELLOW),
              ("Shipped baseline", "baseline_shipped/test_bundle", MAGENTA)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    rng = np.random.default_rng(0)
    for i, (label, folder, colour) in enumerate(others):
        other = test_matches(folder)
        diff = np.array([x["tp"] - y["tp"] for x, y in zip(a, other)])
        mean = diff.mean()
        half = 2.0227 * diff.std(ddof=1) / np.sqrt(len(diff))     # t quantile, 39 df
        only_a = sum(x["win"] and not y["win"] for x, y in zip(a, other))
        only_o = sum(y["win"] and not x["win"] for x, y in zip(a, other))
        y = len(others) - 1 - i
        ax.scatter(diff, y + rng.uniform(-0.18, 0.18, len(diff)), s=14, color=colour,
                   alpha=0.7, linewidths=0)
        ax.plot([mean - half, mean + half], [y, y], color=TEXT, linewidth=2)
        ax.plot(mean, y, "o", color=TEXT, markersize=6)
        ax.text(1.02, y, f"mean {mean:+,.0f} [{mean - half:+,.0f}, {mean + half:+,.0f}]\n"
                f"won only by A / only by other: {only_a} / {only_o}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8)
    ax.axvline(0, color=GREY, linewidth=1)
    ax.set_yticks(range(len(others)))
    ax.set_yticklabels([o[0] for o in reversed(others)])
    ax.set_xlabel("A's terraform points minus the other agent's, same seed and seat")
    ax.set_title("Paired comparison with A on the 40 test matches (black: mean and 95% t-interval)")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:g}K"))
    save(fig, "07_paired_differences.png")


def fig_rules_x_design():
    """The 2x2 table: network design (rows) x play-time rules (columns)."""
    cells = {("C: baseline design", "no rules"): "C_baseline_8M/test_bundle",
             ("C: baseline design", "with rules"): "C_baseline_8M/test_bundle_rules",
             ("A: our design", "no rules"): "A_final/test_bundle_norules",
             ("A: our design", "with rules"): "A_final/test_bundle"}
    rows, cols = ["A: our design", "C: baseline design"], ["no rules", "with rules"]
    wins = np.zeros((2, 2))
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for (r, c), folder in cells.items():
        matches = test_matches(folder)
        i, j = rows.index(r), cols.index(c)
        wins[i, j] = sum(m["win"] for m in matches)
        tp = np.mean([m["tp"] for m in matches])
        dark = wins[i, j] > 20
        ax.text(j, i, f"{int(wins[i, j])} / 40 wins\nmean TP {tp:,.0f}", ha="center", va="center",
                fontsize=11, color="white" if dark else TEXT)
    ax.imshow(wins, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#cce3fd", "#1b64be"]), vmin=0, vmax=40)
    ax.axhline(0.5, color="white", linewidth=3)
    ax.axvline(0.5, color="white", linewidth=3)
    ax.set_xticks([0, 1], cols)
    ax.set_yticks([0, 1], rows)
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Network design x play-time rules (test seeds, 40 matches each)")
    save(fig, "08_rules_x_design.png")


# ----------------------------------------------------------------------
# 09-11: greedy play, checkpoints and the short tests
# ----------------------------------------------------------------------

def fig_greedy_failure():
    """Run A learns in training, but its greedy play (no rules) stays flat."""
    log = read_csv(RUNS / "A_final" / "log.csv")
    ckpt = read_csv(RUNS / "A_final" / "checkpoint_evals.csv")
    rules = read_json(RUNS / "A_final" / "eval_rules_val.json")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x, y = smooth(log["global_step"], log["ep_tp"])
    ax.plot(x, y, color=BLUE, label="training (sampled actions)")
    ax.plot(ckpt["step"], ckpt["mean_tp"], color=TEXT, marker="o", markersize=4, linewidth=1.5,
            label="greedy, no rules, every checkpoint (20 validation games)")
    ax.plot(8_000_000, rules["mean_tp"], "D", color=BLUE, markersize=9, markeredgecolor="white",
            markeredgewidth=2, label="greedy with the play-time rules, final weights")
    end_label(ax, 8_000_000, rules["mean_tp"], f"{rules['wins']}/{rules['games']} wins")
    end_label(ax, ckpt["step"][-1], ckpt["mean_tp"][-1],
              f"{int(ckpt['wins'][-1])}/{int(ckpt['games'][-1])} wins")
    ax.set_ylabel("terraform points per match")
    ax.set_title("Run A: training TP against greedy validation TP")
    millions(ax)
    ax.set_xlim(right=9.0e6)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "09_greedy_failure.png")


def fig_checkpoint_curves():
    """Greedy validation win rate over checkpoints (20 games per point)."""
    runs = [("A_final", "A: greedy, no rules", BLUE, 0),
            ("A1_continue_lowent", "A1: A + lower entropy, no rules", ORANGE, A1_START),
            ("s7_scaffold_1M", "S7: movement rules in training", AQUA, 0),
            ("s7_1_safety_1M", "S7.1: all rules in training", YELLOW, 0)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for run, label, colour, offset in runs:
        c = read_csv(RUNS / run / "checkpoint_evals.csv")
        ax.plot(c["step"] + offset, c["win_rate"], color=colour, marker="o", markersize=4, label=label)
    rules = read_json(RUNS / "A_final" / "eval_rules_val.json")
    ax.plot(8_000_000, rules["win_rate"], "D", color=BLUE, markersize=9, markeredgecolor="white",
            markeredgewidth=2, label="A's final weights + play-time rules")
    ax.set_ylim(-0.02, 1.0)
    ax.set_ylabel("greedy validation win rate")
    ax.set_title("Greedy validation win rate over checkpoints (20 games per point)")
    millions(ax)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "10_greedy_checkpoints.png")


SHORT_RUNS = [("s0_baseline", "S0 baseline design"), ("s1_memory", "S1 + memory"),
              ("s2_masks", "S2 + masks"), ("s3_tilenet", "S3 + our network"),
              ("s4_spawn", "S4 + learned spawning"), ("s5_reward", "S5 potential reward"),
              ("s5_1_reward_tp", "S5.1 + TP term"), ("s6_final_1M", "S6 full, potential reward"),
              ("s6_1_final_1M", "S6.1 + TP term"), ("s6_2_final_1M", "S6.2 full, baseline reward"),
              ("s7_scaffold_1M", "S7 + movement rules"), ("s7_1_safety_1M", "S7.1 + all rules")]


def fig_short_tests():
    """Training TP of every 1M-step test, with its greedy validation result."""
    fig, axes = plt.subplots(3, 4, figsize=(15, 8.5), sharex=True, sharey=True)
    for ax, (run, title) in zip(axes.flat, SHORT_RUNS):
        log = read_csv(RUNS / run / "log.csv")
        greedy = read_json(RUNS / run / "eval_greedy.json")
        x, y = smooth(log["global_step"], log["ep_tp"], width=100_000)
        ax.plot(x, y, color=BLUE)
        ax.axhline(1024, color=GREY, linewidth=1)
        ax.set_title(title, fontsize=10)
        ax.text(0.03, 0.95, f"greedy: {greedy['wins']}/{greedy['games']} wins, "
                f"TP {greedy['mean_tp']:,.0f}", transform=ax.transAxes, va="top", fontsize=8)
        millions(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("training TP")
    fig.suptitle("The 1M-step test runs: training TP (moving average over 100k steps) "
                 "and the greedy validation result (no play-time rules)", y=1.0)
    fig.tight_layout()
    save(fig, "11_short_tests.png")


# ----------------------------------------------------------------------
# 12-13: interface use and the memory
# ----------------------------------------------------------------------

def fig_interface_use():
    """Actions per match read from the official replays (log scale)."""
    kinds = ["move", "mine", "transfer", "build", "spawn"]
    agents = [("A: submitted", "A_final/test_bundle", BLUE),
              ("D: baseline network", "D_slotnet/test_bundle", ORANGE),
              ("B: no memory", "B_no_memory/test_bundle", AQUA),
              ("Shipped baseline", "baseline_shipped/test_bundle", MAGENTA)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    rng = np.random.default_rng(0)
    width = 0.8 / len(agents)
    for k, (label, folder, colour) in enumerate(agents):
        matches = test_matches(folder)
        for i, kind in enumerate(kinds):
            counts = np.array([m["actions"][kind] for m in matches], dtype=float)
            x = i + (k - (len(agents) - 1) / 2) * width
            ax.scatter(x + rng.uniform(-width / 3, width / 3, len(counts)), np.maximum(counts, 0.7),
                       s=10, color=colour, alpha=0.6, linewidths=0, label=label if i == 0 else None)
            ax.plot([x - width / 2.5, x + width / 2.5], [max(np.median(counts), 0.7)] * 2,
                    color=TEXT, linewidth=1.5)
    ax.set_yscale("log")
    ax.set_xticks(range(len(kinds)), kinds)
    ax.set_ylabel("commands issued per match (log)")
    ax.set_title("Use of the action interface, from the 40 official test replays per agent "
                 "(black: median)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=8, markerscale=1.6)
    fig.text(0.01, -0.03, "Counts are commands sent, read from the replays; zero is drawn at 0.7. "
             "The shipped baseline sends build commands that rarely take effect (it has no masks).",
             fontsize=8)
    save(fig, "12_interface_use.png")


def fig_memory():
    """Left: A's weights with and without memory at play time (validation).
    Right: B (trained without memory) against A, per test match."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    on = read_json(RUNS / "A_final" / "eval_rules_val.json")["games_detail"]
    off = read_json(RUNS / "A_final" / "eval_swap_nomem_rules.json")["games_detail"]
    x = np.array([g["tp"] for g in on])
    y = np.array([g["tp"] for g in off])
    axes[0].scatter(x, y, s=40, color=BLUE, edgecolors="white", linewidths=1.5)
    axes[0].set_xlabel("TP with the memory")
    axes[0].set_ylabel("TP with the memory switched off")
    axes[0].set_title("A's weights, memory on and off at play time\n"
                      f"(20 validation games; mean {x.mean():,.0f} vs {y.mean():,.0f})")

    a = test_matches("A_final/test_bundle")
    b = test_matches("B_no_memory/test_bundle")
    x = np.array([m["tp"] for m in a])
    y = np.array([m["tp"] for m in b])
    axes[1].scatter(x, y, s=40, color=AQUA, edgecolors="white", linewidths=1.5)
    axes[1].set_xlabel("TP of A (with memory)")
    axes[1].set_ylabel("TP of B (trained without memory)")
    axes[1].set_title("B against A, same test match\n"
                      f"(40 matches; mean {x.mean():,.0f} vs {y.mean():,.0f})")

    for ax in axes:
        low = min(ax.get_xlim()[0], ax.get_ylim()[0])
        high = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([low, high], [low, high], color=GREY, linewidth=1)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:g}K"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:g}K"))
    fig.text(0.01, -0.03, "Grey line: equal TP. The points fall on both sides of it about equally: single "
             "games differ a lot, but the memory moves neither the mean nor the win rate.", fontsize=8)
    fig.tight_layout()
    save(fig, "13_memory.png")


def main():
    fig_learning_curves()
    fig_training_outcome()
    fig_training_behaviour()
    fig_ppo_diagnostics()
    fig_test_win_rates()
    fig_test_tp()
    fig_paired_differences()
    fig_rules_x_design()
    fig_greedy_failure()
    fig_checkpoint_curves()
    fig_short_tests()
    fig_interface_use()
    fig_memory()


if __name__ == "__main__":
    main()
