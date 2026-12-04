"""Submission agent: runs the trained network with greedy actions (the most
likely valid action), as the assignment's evaluation protocol requires.
Config field sample_actions = True draws the actions from the policy instead.

The bundle folder contains this file, the unmodified main.py and kit.py of
the starter kit, the `rovers` package (encoding, masks, network), the
weights (model.pt) and the run's config (config.json).
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rovers.actions import rover_masks, spawn_mask, translate  # noqa: E402
from rovers.config import Config                               # noqa: E402
from rovers.encoding import Encoder                            # noqa: E402
from rovers.networks import build_net, masked_logits           # noqa: E402


class Agent:
    def __init__(self, agent: str, revealed_params: dict):
        torch.set_num_threads(1)               # evaluation is CPU-only; keep it light
        self.me = int(agent.split("_")[1])
        self.cfg = Config.load(HERE / "config.json")

        # memory starts empty: the runner starts a new process for every match
        self.encoder = Encoder(self.cfg, revealed_params, self.me)

        self.net = build_net(self.cfg)
        self.net.load_state_dict(torch.load(HERE / "model.pt", map_location="cpu"))
        self.net.eval()

        # only used with sample_actions = True: a fixed random stream per seat
        # makes a match replayable
        self.rng = torch.Generator().manual_seed(self.me)

    def act(self, obs: dict, remaining_overage: float) -> dict:
        enc = self.encoder
        enc.update(obs)
        planes, scalars = enc.encode(obs)

        amask = rover_masks(enc, self.cfg.actions)
        if not self.cfg.masks:
            amask = np.ones_like(amask)       # the policy was trained without masks

        with torch.no_grad():
            rover_logits, spawn_logits, _ = self.net(
                torch.as_tensor(planes)[None],
                torch.as_tensor(scalars)[None],
                torch.as_tensor(np.maximum(enc.own_pos, 0), dtype=torch.long)[None],
                torch.as_tensor(enc.own_live)[None],
            )
            rover_logits = masked_logits(rover_logits, torch.as_tensor(amask)[None])
            spawn_logits = masked_logits(spawn_logits, torch.as_tensor(spawn_mask(enc))[None])

        if self.cfg.sample_actions:
            rover_probs = torch.softmax(rover_logits[0], dim=-1)            # (16, A)
            choices = torch.multinomial(rover_probs, 1, generator=self.rng)[:, 0].numpy()
            spawn_probs = torch.softmax(spawn_logits[0], dim=-1)
            spawn_choice = int(torch.multinomial(spawn_probs, 1, generator=self.rng)[0])
        else:
            choices = rover_logits.argmax(-1)[0].numpy()
            spawn_choice = int(spawn_logits.argmax(-1)[0])
        actions, _ = translate(enc, choices, self.cfg.actions, spawn_choice, self.cfg)
        return actions
