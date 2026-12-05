"""PPO training for the rovers agent.

    python train.py configs/s3_tilenet.json          # writes runs/<name>/

The loop follows the baseline (ppo/train.py): collect a rollout from several
games, compute GAE advantages, then a few epochs of PPO minibatch updates.
The config decides every design choice, including the loss:
    loss = "team"   one clipped ratio for the whole team (as the baseline)
    loss = "rover"  one clipped ratio per live rover, with the shared team
                    advantage (as MAPPO)

Output in runs/<name>/: config.json, meta.json, log.csv, model.pt (latest),
checkpoints/step_XXXXXXXX.pt (every cfg.ckpt_every steps).

A continuation run sets cfg.init_checkpoint: it starts from those weights
(with a fresh optimizer) and counts its steps from 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from rovers.config import Config
from rovers.env import TeamEnv
from rovers.networks import build_net, masked_logits

LOG_FIELDS = [
    "global_step", "sps", "episodes", "ep_return", "ep_win", "ep_tp", "ep_enemy_tp",
    "ep_margin", "ep_stage", "ep_greenhouses", "ep_atmos", "ep_max_rovers",
    "ep_spawns", "ep_mine", "ep_transfer", "ep_build", "ep_move", "ep_noop",
    "ep_invalid_share", "ep_rescued", "pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac",
    "explained_var", "lr", "ent_coef",
]
EPISODE_KEYS = ["return", "win", "tp", "enemy_tp", "margin", "stage", "greenhouses",
                "atmos", "max_rovers", "spawns", "mine", "transfer", "build", "move",
                "noop", "invalid_share", "rescued"]
# episodes.csv: one row per finished match, for analysis beyond the 20-match averages
MATCH_FIELDS = ["global_step", "game", "seed", "seat", "steps", "win", "return", "tp",
                "enemy_tp", "margin", "stage", "greenhouses", "atmos", "solars", "habitats",
                "max_rovers", "spawns", "mine", "transfer", "build", "move", "noop",
                "decisions", "invalid", "invalid_share", "rescued"]


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def git_info() -> dict:
    """The current commit, and whether the code differs from it ("dirty")."""
    def git(*args):
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True)
    try:
        changed = [line[3:] for line in git("status", "--porcelain").splitlines()
                   if not line[3:].startswith("runs/")]
        return {"git_commit": git("rev-parse", "HEAD").strip(),
                "git_dirty": bool(changed), "git_changed_files": changed}
    except Exception:
        return {"git_commit": "no-commit", "git_dirty": True, "git_changed_files": []}


# ----------------------------------------------------------------------
# policy helpers
# ----------------------------------------------------------------------

def log_probs(net, batch: dict):
    """Forward pass; returns masked log-probabilities and the value."""
    rover_logits, spawn_logits, value = net(batch["planes"], batch["scalars"],
                                            batch["pos"], batch["live"])
    rover_logp = torch.log_softmax(masked_logits(rover_logits, batch["pmask"]), dim=-1)
    spawn_logp = torch.log_softmax(masked_logits(spawn_logits, batch["smask"]), dim=-1)
    return rover_logp, spawn_logp, value


def entropy(logp: torch.Tensor) -> torch.Tensor:
    """Entropy over the last axis; masked actions (probability 0) add 0."""
    p = logp.exp()
    return -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(-1)


def to_batch(obs_list: list[dict], cfg: Config, device) -> dict:
    """Stack the observations of all games into tensors on the device."""
    stack = lambda key: np.stack([o[key] for o in obs_list])
    amask = stack("amask")
    pmask = amask if cfg.masks else np.ones_like(amask)      # what the policy obeys
    return {
        "planes": torch.as_tensor(stack("planes"), device=device),
        "scalars": torch.as_tensor(stack("scalars"), device=device),
        "pos": torch.as_tensor(stack("pos"), dtype=torch.long, device=device),
        "live": torch.as_tensor(stack("live"), device=device),
        "pmask": torch.as_tensor(pmask, device=device),
        "smask": torch.as_tensor(stack("smask"), device=device),
    }


# ----------------------------------------------------------------------
# main loop
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    run_dir = Path(args.runs) / cfg.name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.json")

    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    (run_dir / "meta.json").write_text(json.dumps({
        **git_info(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device), "torch": torch.__version__, "python": platform.python_version(),
    }, indent=2) + "\n")
    print(f"run {cfg.name} on {device}")

    # games, network, optimizer
    envs = [TeamEnv(cfg, seed=cfg.seed * 1000 + i) for i in range(cfg.num_envs)]
    obs = [env.reset() for env in envs]
    net = build_net(cfg).to(device)
    if cfg.init_checkpoint:
        # a continuation: start from the weights of an earlier run
        net.load_state_dict(torch.load(cfg.init_checkpoint, map_location=device))
        print(f"starting from {cfg.init_checkpoint}")
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    learned_spawn = cfg.spawn == "learned"

    T, N = cfg.num_steps, cfg.num_envs
    batch_size = T * N
    num_updates = cfg.total_steps // batch_size

    # rollout storage, shape (T, N, ...); planes in half precision to save memory
    first = to_batch(obs, cfg, device)
    store = {key: torch.zeros((T,) + tuple(value.shape), dtype=value.dtype, device=device)
             for key, value in first.items()}
    store["planes"] = store["planes"].half()
    U = first["pos"].shape[1]
    actions = torch.zeros((T, N, U), dtype=torch.long, device=device)
    old_logp = torch.zeros((T, N, U), device=device)
    spawn_act = torch.zeros((T, N), dtype=torch.long, device=device)
    spawn_old_logp = torch.zeros((T, N), device=device)
    values = torch.zeros((T, N), device=device)
    rewards = torch.zeros((T, N), device=device)
    dones = torch.zeros((T, N), device=device)

    recent = deque(maxlen=20)          # the last 20 finished episodes
    global_step, start = 0, time.time()
    log_path = run_dir / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(LOG_FIELDS)
    matches_path = run_dir / "episodes.csv"
    with open(matches_path, "w", newline="") as f:
        csv.writer(f).writerow(MATCH_FIELDS)

    for update in range(1, num_updates + 1):
        done_frac = (update - 1) / num_updates          # share of the run already done
        if cfg.lr_decay:
            for group in optimizer.param_groups:
                group["lr"] = cfg.lr * (1.0 - done_frac)

        # entropy weight: constant, or falling linearly to cfg.ent_coef_end
        ent_coef = cfg.ent_coef
        if cfg.ent_coef_end is not None:
            ent_coef = cfg.ent_coef + done_frac * (cfg.ent_coef_end - cfg.ent_coef)

        # ---------------- 1. collect a rollout -----------------------------
        for t in range(T):
            batch = to_batch(obs, cfg, device)
            with torch.no_grad():
                rover_logp, spawn_logp, value = log_probs(net, batch)
                act = torch.distributions.Categorical(logits=rover_logp).sample()
                s_act = torch.distributions.Categorical(logits=spawn_logp).sample()

            for key, val in batch.items():
                store[key][t] = val
            actions[t] = act
            old_logp[t] = rover_logp.gather(-1, act[..., None]).squeeze(-1)
            spawn_act[t] = s_act
            spawn_old_logp[t] = spawn_logp.gather(-1, s_act[:, None]).squeeze(-1)
            values[t] = value

            act_np, s_np = act.cpu().numpy(), s_act.cpu().numpy()
            for i, env in enumerate(envs):
                o, r, done, info = env.step(act_np[i], int(s_np[i]))
                rewards[t, i] = r
                dones[t, i] = float(done)
                if done:
                    recent.append(info)
                    record = {**info, "global_step": global_step + i + 1, "game": i}
                    with open(matches_path, "a", newline="") as f:
                        csv.writer(f).writerow([record[k] for k in MATCH_FIELDS])
                    o = env.reset()
                obs[i] = o
            global_step += N

        # ---------------- 2. advantages (GAE) -----------------------------
        # The end of a match (step 1,024 or domination) is terminal for us,
        # so `done` stops both the bootstrap and the recursion.
        with torch.no_grad():
            _, _, next_value = log_probs(net, to_batch(obs, cfg, device))
            advantages = torch.zeros_like(rewards)
            last = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                not_done = 1.0 - dones[t]
                next_v = next_value if t == T - 1 else values[t + 1]
                delta = rewards[t] + cfg.gamma * next_v * not_done - values[t]
                last = delta + cfg.gamma * cfg.gae_lambda * not_done * last
                advantages[t] = last
            returns = advantages + values

        # ---------------- 3. PPO update -----------------------------------
        flat = {key: val.flatten(0, 1) for key, val in store.items()}
        f_act, f_old = actions.flatten(0, 1), old_logp.flatten(0, 1)
        f_sact, f_sold = spawn_act.flatten(0, 1), spawn_old_logp.flatten(0, 1)
        f_adv, f_ret = advantages.flatten(), returns.flatten()

        stats = {"pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
        for _ in range(cfg.epochs):
            for mb in torch.randperm(batch_size, device=device).chunk(cfg.minibatches):
                mb_batch = {key: val[mb] for key, val in flat.items()}
                mb_batch["planes"] = mb_batch["planes"].float()
                rover_logp, spawn_logp, value = log_probs(net, mb_batch)

                new_lp = rover_logp.gather(-1, f_act[mb][..., None]).squeeze(-1)  # (b, U)
                ent_u = entropy(rover_logp)                                       # (b, U)
                adv = f_adv[mb]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                new_s = spawn_logp.gather(-1, f_sact[mb][:, None]).squeeze(-1)
                ent_s = entropy(spawn_logp)

                if cfg.loss == "team":
                    # one ratio for the whole team action (all 16 slots)
                    log_ratio = new_lp.sum(1) - f_old[mb].sum(1)
                    ent = ent_u.sum(1)
                    if learned_spawn:
                        log_ratio = log_ratio + (new_s - f_sold[mb])
                        ent = ent + ent_s
                    ratio = log_ratio.exp()
                    pg_loss = torch.max(-adv * ratio,
                                        -adv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                    ent_bonus = ent.mean()
                    kl_terms, clip_terms = log_ratio, ratio
                else:
                    # one ratio per live rover, each clipped on its own
                    live = mb_batch["live"].float()
                    n_live = live.sum().clamp(min=1.0)
                    log_ratio = new_lp - f_old[mb]
                    ratio = log_ratio.exp()
                    a = adv[:, None]
                    per_rover = torch.max(-a * ratio,
                                          -a * ratio.clamp(1 - cfg.clip, 1 + cfg.clip))
                    pg_loss = (per_rover * live).sum() / n_live
                    ent_bonus = (ent_u * live).sum() / n_live
                    kl_terms, clip_terms = log_ratio[live > 0], ratio[live > 0]
                    if learned_spawn:
                        s_log_ratio = new_s - f_sold[mb]
                        s_ratio = s_log_ratio.exp()
                        pg_loss = pg_loss + torch.max(
                            -adv * s_ratio,
                            -adv * s_ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                        ent_bonus = ent_bonus + ent_s.mean()

                v_loss = 0.5 * ((value - f_ret[mb]) ** 2).mean()
                loss = pg_loss - ent_coef * ent_bonus + cfg.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    stats["pg_loss"].append(pg_loss.item())
                    stats["v_loss"].append(v_loss.item())
                    stats["entropy"].append(ent_bonus.item())
                    stats["approx_kl"].append(((kl_terms.exp() - 1) - kl_terms).mean().item())
                    stats["clip_frac"].append(((clip_terms - 1).abs() > cfg.clip).float().mean().item())

        # ---------------- 4. log and save -----------------------------------
        var_ret = f_ret.var()
        explained = (1 - (f_ret - values.flatten()).var() / var_ret).item() if var_ret > 0 else 0.0
        sps = int(global_step / (time.time() - start))
        ep = {k: (float(np.mean([e[k] for e in recent])) if recent else float("nan"))
              for k in EPISODE_KEYS}
        row = [global_step, sps, len(recent)] + [ep[k] for k in EPISODE_KEYS]
        row += [float(np.mean(stats[k])) for k in ("pg_loss", "v_loss", "entropy",
                                                  "approx_kl", "clip_frac")]
        row += [explained, optimizer.param_groups[0]["lr"], ent_coef]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])

        torch.save(net.state_dict(), run_dir / "model.pt")
        if global_step // cfg.ckpt_every > (global_step - batch_size) // cfg.ckpt_every:
            torch.save(net.state_dict(), run_dir / "checkpoints" / f"step_{global_step:08d}.pt")

        print(f"step {global_step:>9,} | {sps:4d} sps | return {ep['return']:7.2f} | "
              f"win {ep['win']:.2f} | tp {ep['tp']:6.0f} | margin {ep['margin']:7.0f} | "
              f"invalid {ep['invalid_share']:.2f} | kl {np.mean(stats['approx_kl']):.4f}",
              flush=True)

    # always keep the final weights as a checkpoint too
    final = run_dir / "checkpoints" / f"step_{global_step:08d}.pt"
    if not final.exists():
        torch.save(net.state_dict(), final)
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
