"""Observation encoding and map memory.

The engine forgets everything that leaves the team's vision. The Encoder
keeps a small memory between steps and turns each observation into

    planes  : float32 array (K, 32, 32)  map-shaped input for the CNN
    scalars : float32 array (S,)         numbers without a position

Two encodings exist:
    "base12"  the PPO baseline's 12 planes and 10 scalars (no memory)
    "full"    31 planes and 12 scalars, with the map memory (our design)

Call update(obs) once per step, then encode(). The same Encoder runs in
training and inside the submission bundle, so both see identical inputs.
"""

from __future__ import annotations

import numpy as np

from .constants import (
    ATMO, CRATER, DUST, GREENHOUSE, HABITAT, ICE, ORE, PLAIN, SOLAR, UNSEEN,
)

AGE_CAP = 100.0      # a tile not seen for 100+ steps counts as "long ago"
TRACE_DECAY = 0.95   # an enemy rover's trace fades to half in about 14 steps
DIST_REFRESH = 8     # recompute the distance plane every 8 steps

N_PLANES = {"base12": 12, "full": 31}
N_SCALARS = {"base12": 10, "full": 12}


class Encoder:
    """Memory plus encoding for one team in one match."""

    def __init__(self, cfg, params: dict, me: int):
        self.cfg = cfg
        self.p = params
        self.me = me
        self.n = params["map_size"]
        self.max_units = params["max_units"]
        self.max_buildings = params["max_buildings"]
        self.reset()

    # ------------------------------------------------------------------
    # memory
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Forget everything (call at the start of each match)."""
        n = self.n

        self.terrain = np.full((n, n), UNSEEN, dtype=np.int8)     # remembered terrain
        self.age = np.full((n, n), AGE_CAP, dtype=np.float32)     # steps since seen
        self.enemy_building = np.full((n, n), -1, dtype=np.int8)  # last seen type
        self.enemy_trace = np.zeros((n, n), dtype=np.float32)     # fading rover marks

        self.distance = np.ones((n, n), dtype=np.float32)         # path distance plane
        self._distance_key = None

        # where each rover came from with its last move (-1 = unknown);
        # used by the no-backtrack mask of the movement scaffolding
        self.own_pos = None
        self.last_cell = np.full((self.max_units, 2), -1, dtype=np.int64)

        # turns since each rover's cargo last changed (mined or unloaded);
        # used by the stuck-breaker
        self.own_cargo = np.zeros(self.max_units, dtype=np.int64)
        self.idle_turns = np.zeros(self.max_units, dtype=np.int64)

    def update(self, obs: dict) -> None:
        """Read one observation into the memory and the per-step facts."""
        visible = np.asarray(obs["sensor_mask"], dtype=bool)
        terrain_now = np.asarray(obs["terrain"], dtype=np.int8)

        if self.cfg.memory:
            # terrain never changes, so the last seen value stays true
            self.terrain[visible] = terrain_now[visible]
            if self.cfg.symmetry:
                self._fill_by_symmetry()

            # ages grow by one; visible tiles are fresh
            self.age += 1.0
            self.age[visible] = 0.0
            np.minimum(self.age, AGE_CAP, out=self.age)

            # enemy rovers move, so their old marks fade
            self.enemy_trace *= TRACE_DECAY

            # visible tiles are re-read below (a building may be gone)
            self.enemy_building[visible] = -1
        else:
            # ablation: no memory, only what is visible right now
            self.terrain = terrain_now.copy()
            self.age = np.where(visible, 0.0, AGE_CAP).astype(np.float32)
            self.enemy_trace[:] = 0.0
            self.enemy_building[:] = -1

        self.visible = visible
        self.terrain_now = terrain_now
        self.step = int(obs["step"])

        self._read_units(obs)
        self._read_buildings(obs)
        self._read_team(obs)

        if self.cfg.obs == "full" and self.cfg.dist_helper:
            self._update_distance()

    def _fill_by_symmetry(self) -> None:
        """Every map is symmetric under 90-degree rotations, so one seen
        tile also tells us the terrain of its three rotated partners."""
        for k in (1, 2, 3):
            rotated = np.rot90(self.terrain, k)
            unknown = (self.terrain == UNSEEN) & (rotated != UNSEEN)
            self.terrain[unknown] = rotated[unknown]

    # ------------------------------------------------------------------
    # per-step facts (used by the encoding and by the action masks)
    # ------------------------------------------------------------------

    def _read_units(self, obs: dict) -> None:
        n, me = self.n, self.me
        pos = np.asarray(obs["units_pos"])
        stat = np.asarray(obs["units_stat"])
        mask = np.asarray(obs["units_mask"], dtype=bool)

        # own rovers, indexed by their slot (0..15)
        live = mask[me].copy()
        new_pos = np.where(live[:, None], pos[me], -1).astype(np.int64)

        # remember the cell a rover left when it moved; forget it for empty slots
        if self.own_pos is not None:
            moved = live & self.own_live & np.any(new_pos != self.own_pos, axis=1)
            self.last_cell[moved] = self.own_pos[moved]
        self.last_cell[~live] = -1

        # count turns without a cargo change; a new or empty slot starts at 0
        cargo = np.where(live, stat[me, :, 1] + stat[me, :, 2], 0).astype(np.int64)
        if self.own_pos is not None:
            same = live & self.own_live & (cargo == self.own_cargo)
            self.idle_turns = np.where(same, self.idle_turns + 1, 0)
        self.own_cargo = cargo

        self.own_live = live
        self.own_pos = new_pos
        self.own_hp = np.where(self.own_live, stat[me, :, 0], 0)
        self.own_ice = np.where(self.own_live, stat[me, :, 1], 0)
        self.own_ore = np.where(self.own_live, stat[me, :, 2], 0)

        # tiles that hold one of our rovers
        self.own_here = np.zeros((n, n), dtype=bool)
        for slot in np.flatnonzero(live):
            self.own_here[new_pos[slot, 0], new_pos[slot, 1]] = True

        # tiles that hold any visible unit, and visible enemy rovers
        self.occupied = np.zeros((n, n), dtype=bool)
        self.enemy_now = np.zeros((n, n), dtype=bool)
        for team in range(pos.shape[0]):
            for slot in np.flatnonzero(mask[team]):
                x, y = int(pos[team, slot, 0]), int(pos[team, slot, 1])
                self.occupied[x, y] = True
                if team != me:
                    self.enemy_now[x, y] = True
                    self.enemy_trace[x, y] = 1.0

    def _read_buildings(self, obs: dict) -> None:
        n, me = self.n, self.me
        pos = np.asarray(obs["buildings_pos"])
        stat = np.asarray(obs["buildings_stat"])
        mask = np.asarray(obs["buildings_mask"], dtype=bool)

        self.own_building = np.full((n, n), -1, dtype=np.int8)
        self.own_counts = {HABITAT: 0, SOLAR: 0, GREENHOUSE: 0, ATMO: 0}
        self.habitat_slots = []          # (building slot, list of its tiles)

        for team in range(pos.shape[0]):
            for slot in np.flatnonzero(mask[team]):
                btype = int(stat[team, slot, 0])
                tiles = building_tiles(int(pos[team, slot, 0]), int(pos[team, slot, 1]),
                                       btype, n)
                for x, y in tiles:
                    if team == me:
                        self.own_building[x, y] = btype
                    else:
                        self.enemy_building[x, y] = btype
                if team == me:
                    self.own_counts[btype] += 1
                    if btype == HABITAT:
                        self.habitat_slots.append((int(slot), tiles))

        self.own_habitat = self.own_building == HABITAT
        # buildings block movement, except our own habitat tiles
        self.blocked = ((self.own_building >= 0) & ~self.own_habitat) | (self.enemy_building >= 0)

    def _read_team(self, obs: dict) -> None:
        me = self.me
        tp = np.asarray(obs["teams_tp"])
        alive = np.asarray(obs["teams_alive"], dtype=bool)

        self.energy = int(obs["my_energy"])
        self.water = int(obs["my_water"])
        self.metal = int(obs["my_metal"])
        self.raw_ice = int(obs["my_raw_ice"])
        self.raw_ore = int(obs["my_raw_ore"])
        self.stage = int(np.asarray(obs["teams_stage"])[me])
        self.tp = float(tp[me])
        self.is_day = bool(obs["is_day"])
        self.storm = bool(obs["storm"])

        enemies = [t for t in range(len(tp)) if t != me and alive[t]]
        self.enemy_tp = max((float(tp[t]) for t in enemies), default=0.0)

    def _update_distance(self) -> None:
        """Path distance (in moves) from every tile to the nearest own
        habitat tile, around craters and buildings. Unknown tiles count as
        passable. Recomputed every few steps, or when the habitats change."""
        habitat_key = tuple(np.flatnonzero(self.own_habitat))
        key = (habitat_key, self.step // DIST_REFRESH)
        if key == self._distance_key:
            return
        self._distance_key = key

        passable = (self.terrain != CRATER) & ~self.blocked
        steps = torus_bfs(self.own_habitat, passable)
        self.distance = np.minimum(steps, 32).astype(np.float32) / 32.0

    # ------------------------------------------------------------------
    # encoding
    # ------------------------------------------------------------------

    def encode(self, obs: dict) -> tuple[np.ndarray, np.ndarray]:
        if self.cfg.obs == "base12":
            return encode_base12(obs, self.p, self.me)
        return self._encode_full()

    def _encode_full(self) -> tuple[np.ndarray, np.ndarray]:
        n, cargo = self.n, float(self.p["rover_cargo"])
        planes = np.zeros((N_PLANES["full"], n, n), dtype=np.float32)

        # 0-5: remembered terrain, one plane per type
        for i, code in enumerate((PLAIN, ICE, ORE, CRATER, DUST, UNSEEN)):
            planes[i] = self.terrain == code

        # 6-7: visible now, and how long ago each tile was seen
        planes[6] = self.visible
        planes[7] = self.age / AGE_CAP

        # 8-11: own rovers (presence, ice cargo, ore cargo, hit points)
        for slot in np.flatnonzero(self.own_live):
            x, y = self.own_pos[slot]
            planes[8, x, y] = 1.0
            planes[9, x, y] = self.own_ice[slot] / cargo
            planes[10, x, y] = self.own_ore[slot] / cargo
            planes[11, x, y] = self.own_hp[slot] / self.p["rover_hp"]

        # 12-13: enemy rovers now, and the fading trace of past sightings
        planes[12] = self.enemy_now
        planes[13] = self.enemy_trace

        # 14-21: own buildings and remembered enemy buildings, by type
        for i, btype in enumerate((HABITAT, SOLAR, GREENHOUSE, ATMO)):
            planes[14 + i] = self.own_building == btype
            planes[18 + i] = self.enemy_building == btype

        # 22: path distance to the nearest own habitat
        planes[22] = self.distance

        # 23-30: some scalars, repeated on every tile ("early fusion")
        scalars = self._scalars()
        for i, value in enumerate(scalars[[0, 1, 2, 5, 6, 7, 8, 10]]):
            planes[23 + i] = value

        return planes, scalars

    def _scalars(self) -> np.ndarray:
        margin = (self.tp - self.enemy_tp) / 500.0
        return np.array([
            self.energy / 500.0,                          # 0
            min(self.water, 300) / 300.0,                 # 1
            min(self.metal, 300) / 300.0,                 # 2
            min(self.raw_ice, 40) / 40.0,                 # 3
            min(self.raw_ore, 50) / 50.0,                 # 4
            self.stage / 3.0,                             # 5
            self.step / self.p["max_steps"],              # 6  time
            float(self.is_day),                           # 7
            float(self.storm),                            # 8
            min(self.tp, 6000.0) / 2000.0,                # 9
            float(np.clip(margin, -2.0, 2.0)),            # 10 TP margin
            self.own_live.sum() / self.max_units,         # 11
        ], dtype=np.float32)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def building_tiles(bx: int, by: int, btype: int, n: int) -> list[tuple[int, int]]:
    """Tiles covered by a building (habitats are 2x2 from their anchor)."""
    if btype == HABITAT:
        return [((bx + dx) % n, (by + dy) % n) for dx in (0, 1) for dy in (0, 1)]
    return [(bx, by)]


def torus_bfs(sources: np.ndarray, passable: np.ndarray) -> np.ndarray:
    """Breadth-first search on the torus with 4-neighbour moves.
    Returns the number of moves from each tile to the nearest source
    (999 where no path exists). Uses whole-array numpy operations."""
    dist = np.full(sources.shape, 999, dtype=np.int16)
    dist[sources] = 0
    reached = sources.copy()
    frontier = sources.copy()

    d = 0
    while frontier.any():
        d += 1
        neighbours = (np.roll(frontier, 1, 0) | np.roll(frontier, -1, 0)
                      | np.roll(frontier, 1, 1) | np.roll(frontier, -1, 1))
        new = neighbours & passable & ~reached
        dist[new] = d
        reached |= new
        frontier = new
    return dist


def encode_base12(obs: dict, p: dict, me: int) -> tuple[np.ndarray, np.ndarray]:
    """The PPO baseline's encoding (kits/ppo/wrappers.py), for any seat."""
    n = p["map_size"]
    planes = np.zeros((12, n, n), dtype=np.float32)
    terrain = np.asarray(obs["terrain"])

    planes[0] = terrain == ICE
    planes[1] = terrain == ORE
    planes[2] = terrain == CRATER
    planes[3] = terrain == DUST
    planes[4] = terrain == UNSEEN
    planes[5] = np.asarray(obs["sensor_mask"], dtype=bool)

    upos, ustat = np.asarray(obs["units_pos"]), np.asarray(obs["units_stat"])
    umask = np.asarray(obs["units_mask"], dtype=bool)
    bpos, bstat = np.asarray(obs["buildings_pos"]), np.asarray(obs["buildings_stat"])
    bmask = np.asarray(obs["buildings_mask"], dtype=bool)

    for team in range(upos.shape[0]):
        own = team == me
        for slot in np.flatnonzero(umask[team]):
            x, y = int(upos[team, slot, 0]), int(upos[team, slot, 1])
            if own:
                planes[6, x, y] = 1.0
                planes[7, x, y] = (ustat[team, slot, 1] + ustat[team, slot, 2]) / p["rover_cargo"]
            else:
                planes[8, x, y] = 1.0
        for slot in np.flatnonzero(bmask[team]):
            btype = int(bstat[team, slot, 0])
            plane = (9 if btype == HABITAT else 10) if own else 11
            for x, y in building_tiles(int(bpos[team, slot, 0]), int(bpos[team, slot, 1]),
                                       btype, n):
                planes[plane, x, y] = 1.0

    tp = np.asarray(obs["teams_tp"])
    enemy_tp = max((float(tp[t]) for t in range(len(tp)) if t != me), default=0.0)
    scalars = np.array([
        obs["my_energy"] / 500.0,
        min(obs["my_water"], 300) / 300.0,
        min(obs["my_metal"], 300) / 300.0,
        tp[me] / 1000.0,
        np.asarray(obs["teams_stage"])[me] / 3.0,
        obs["step"] / p["max_steps"],
        float(obs["is_day"]),
        float(obs["storm"]),
        umask[me].sum() / p["max_units"],
        enemy_tp / 1000.0,
    ], dtype=np.float32)
    return planes, scalars
