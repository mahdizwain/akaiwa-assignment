"""The two policy networks.

Both take a batch of observations and return
    rover_logits  (B, 16, A)   one row of action logits per rover slot
    spawn_logits  (B, 2)       [wait, spawn]
    value         (B,)         the team critic's estimate of the return

SlotNet  the PPO baseline's network: a small strided CNN, a dense layer,
         and 16 fixed slot heads. A slot does not know where its rover is.

TileNet  our network: fully convolutional at half resolution, with circular
         padding for the torus. It outputs logits at every tile, and each
         rover reads the logits at its own tile.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import ACTION_SETS
from .encoding import N_PLANES, N_SCALARS


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Module:
    """Orthogonal weights, as in the baseline (and most PPO code)."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Give invalid actions a huge negative logit, so their probability is 0."""
    return logits.masked_fill(~mask, -1e9)


# ----------------------------------------------------------------------
# SlotNet: the baseline's architecture
# ----------------------------------------------------------------------

class SlotNet(nn.Module):
    def __init__(self, in_planes: int, n_scalars: int, n_actions: int,
                 max_units: int = 16, map_size: int = 32):
        super().__init__()
        self.max_units = max_units
        self.n_actions = n_actions

        # 32x32 -> 16x16 -> 8x8, then flatten
        self.body = nn.Sequential(
            layer_init(nn.Conv2d(in_planes, 16, 4, stride=2, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(16, 32, 4, stride=2, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 32, 3, stride=1, padding=1)), nn.ReLU(),
            nn.Flatten(),
        )
        flat = 32 * (map_size // 4) ** 2
        self.trunk = nn.Sequential(layer_init(nn.Linear(flat + n_scalars, 256)), nn.ReLU())

        self.actor = layer_init(nn.Linear(256, max_units * n_actions), std=0.01)
        self.spawn = layer_init(nn.Linear(256, 2), std=0.01)
        self.critic = layer_init(nn.Linear(256, 1), std=1.0)

    def forward(self, planes, scalars, pos, live):
        h = self.trunk(torch.cat([self.body(planes), scalars], dim=1))
        rover_logits = self.actor(h).view(-1, self.max_units, self.n_actions)
        return rover_logits, self.spawn(h), self.critic(h).squeeze(-1)


# ----------------------------------------------------------------------
# TileNet: our architecture
# ----------------------------------------------------------------------

class CircularConv2d(nn.Module):
    """A convolution on the torus: pad by wrapping around, then convolve.
    A tile at the left edge then sees the right edge as its neighbour."""

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, pad: int = 1):
        super().__init__()
        self.pad = pad
        self.conv = layer_init(nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=0))

    def forward(self, x):
        x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="circular")
        return self.conv(x)


class ResBlock(nn.Module):
    """Two 3x3 circular convolutions with a skip connection."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = CircularConv2d(channels, channels, 3)
        self.conv2 = CircularConv2d(channels, channels, 3)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class TileNet(nn.Module):
    def __init__(self, in_planes: int, n_scalars: int, n_actions: int,
                 channels: int = 32, blocks: int = 4):
        super().__init__()
        c = channels

        # 32x32 -> 16x16 (half resolution: four times less work per layer)
        self.stem = CircularConv2d(in_planes, c, kernel=4, stride=2, pad=1)
        self.blocks = nn.Sequential(*[ResBlock(c) for _ in range(blocks)])

        # global context: a summary of the whole map plus the scalars
        self.context = nn.Sequential(
            layer_init(nn.Linear(2 * c + n_scalars, 128)), nn.ReLU(),
            layer_init(nn.Linear(128, c)),
        )

        # back to 32x32, plus a cheap full-resolution path for tile detail
        self.up = nn.ConvTranspose2d(c, c, kernel_size=2, stride=2)
        self.skip = layer_init(nn.Conv2d(in_planes, c, kernel_size=1))

        # heads
        self.rover_head = layer_init(nn.Conv2d(c, n_actions, kernel_size=1), std=0.01)
        self.spawn_head = nn.Sequential(layer_init(nn.Linear(c, 64)), nn.ReLU(),
                                        layer_init(nn.Linear(64, 2), std=0.01))
        self.value_head = nn.Sequential(layer_init(nn.Linear(c, 64)), nn.ReLU(),
                                        layer_init(nn.Linear(64, 1), std=1.0))

    def forward(self, planes, scalars, pos, live):
        f = self.blocks(F.relu(self.stem(planes)))                  # (B, C, 16, 16)

        summary = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3)), scalars], dim=1)
        g = self.context(summary)                                   # (B, C)
        f = f + g[:, :, None, None]                                 # every tile knows g

        f = F.relu(self.up(f) + self.skip(planes))                  # (B, C, 32, 32)
        logit_map = self.rover_head(f)                              # (B, A, 32, 32)

        rover_logits = gather_at_positions(logit_map, pos)          # (B, 16, A)
        return rover_logits, self.spawn_head(g), self.value_head(g).squeeze(-1)


def gather_at_positions(maps: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Read a (B, A, H, W) map at each rover's tile.
    pos is (B, U, 2) with (x, y); returns (B, U, A)."""
    b, a, h, w = maps.shape
    index = pos[..., 0] * w + pos[..., 1]                      # (B, U): flat tile index
    flat = maps.flatten(2)                                     # (B, A, H*W)
    picked = flat.gather(2, index[:, None, :].expand(b, a, index.shape[1]))
    return picked.transpose(1, 2)                              # (B, U, A)


# ----------------------------------------------------------------------

def build_net(cfg) -> nn.Module:
    n_actions = len(ACTION_SETS[cfg.actions])
    k, s = N_PLANES[cfg.obs], N_SCALARS[cfg.obs]
    if cfg.net == "slot":
        return SlotNet(k, s, n_actions)
    if cfg.net == "tile":
        return TileNet(k, s, n_actions, cfg.channels, cfg.blocks)
    raise ValueError(f"unknown net {cfg.net!r}")
