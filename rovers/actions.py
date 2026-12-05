"""Action masks, and the translation from policy choices to engine commands.

For each rover the policy picks an index into an action set
(constants.ACTION_SETS). This module

    1. computes which indices do something in the current state (masks),
       plus, if cfg.move_scaffold, two movement rules that stop the loops a
       greedy policy falls into (see no_backtrack and action_is_valid);
       if cfg.no_idle, "do nothing" only when nothing else is valid; and if
       cfg.stuck_turns, a scripted stuck-breaker (see rescue_action),
    2. turns the chosen indices into engine commands [code, dx, dy]; a build
       action gets its tile from a simple rule, and each tile and each unit
       of metal/water is reserved so two rovers never claim the same one,
    3. sets the spawn flags (scripted rule, or the policy's spawn choice).

All functions read the per-step facts that Encoder.update() prepared.
"""

from __future__ import annotations

import numpy as np

from .constants import (
    A_MINE, A_NOOP, A_TRANSFER, ACTION_SETS, BUILD_TYPE, COST_KEYS, CRATER,
    HABITAT, HABITAT_SPAN, ICE, MIN_STAGE, MOVE_DELTAS, NEIGHBOURS8, ORE, PLAIN,
    UNSEEN,
)
from .encoding import torus_bfs


# ----------------------------------------------------------------------
# masks
# ----------------------------------------------------------------------

def rover_masks(enc, action_set: str) -> np.ndarray:
    """Boolean array (max_units, n_actions): True = the action does something.
    Rows of empty slots stay all-True; their actions are ignored anyway."""
    codes = ACTION_SETS[action_set]
    masks = np.ones((enc.max_units, len(codes)), dtype=bool)
    free = free_tiles(enc)

    for slot in np.flatnonzero(enc.own_live):
        x, y = enc.own_pos[slot]
        cargo = int(enc.own_ice[slot] + enc.own_ore[slot])
        for i, code in enumerate(codes):
            masks[slot, i] = action_is_valid(enc, code, x, y, cargo, free)
        if enc.cfg.move_scaffold:
            no_backtrack(enc, masks[slot], codes, slot, x, y)

        # no idling: "do nothing" only if it is the only valid action
        noop = codes.index(A_NOOP)
        if enc.cfg.no_idle and masks[slot].sum() > 1:
            masks[slot, noop] = False

        # stuck-breaker: the mask allows exactly one action, chosen by a
        # script, so the policy (greedy or sampled) must take it
        if enc.cfg.stuck_turns and enc.idle_turns[slot] >= enc.cfg.stuck_turns:
            forced = rescue_action(enc, masks[slot], codes, x, y, cargo)
            masks[slot] = False
            masks[slot, forced] = True
    return masks


def action_is_valid(enc, code: int, x: int, y: int, cargo: int, free: np.ndarray) -> bool:
    n = enc.n

    if code == A_NOOP:
        return True

    if code in MOVE_DELTAS:
        dx, dy = MOVE_DELTAS[code]
        tx, ty = (x + dx) % n, (y + dy) % n
        if enc.cfg.move_scaffold and enc.own_here[tx, ty]:
            return False                 # a teammate stands there (stops deadlocks and swaps)
        return enc.terrain[tx, ty] != CRATER and not enc.blocked[tx, ty]

    if code == A_MINE:
        return enc.terrain_now[x, y] in (ICE, ORE) and cargo < enc.p["rover_cargo"]

    if code == A_TRANSFER:
        return cargo > 0 and near_own_habitat(enc, x, y)

    if code in BUILD_TYPE:
        btype = BUILD_TYPE[code]
        return (enc.stage >= MIN_STAGE[btype]
                and n_buildings(enc) < enc.max_buildings          # a team owns at most 24
                and can_afford(enc, btype, enc.metal, enc.water)
                and find_build_tile(enc, x, y, btype, free, set()) is not None)

    return False


def no_backtrack(enc, row: np.ndarray, codes, slot: int, x: int, y: int) -> None:
    """Movement scaffolding: forbid the move straight back to the cell the
    rover just left, unless it is the rover's only valid move (a dead end).
    A greedy policy sees the same state again after going back, so without
    this rule it can step back and forth forever. Changes `row` in place."""
    lx, ly = enc.last_cell[slot]
    if lx < 0:
        return
    n = enc.n
    moves = [i for i, code in enumerate(codes) if code in MOVE_DELTAS and row[i]]
    for i in moves:
        dx, dy = MOVE_DELTAS[codes[i]]
        if ((x + dx) % n, (y + dy) % n) == (lx, ly) and len(moves) > 1:
            row[i] = False


def rescue_action(enc, row: np.ndarray, codes, x: int, y: int, cargo: int) -> int:
    """Stuck-breaker (scripted safety net). For a rover whose cargo has not
    changed for cfg.stuck_turns turns: unload if it can, else mine if it
    can, else take the valid move that brings it closest to home (if it
    carries cargo) or to the nearest known ice/ore (unexplored tiles if none
    is known). It stays in control until the rover's cargo changes.
    Returns an index into `codes` that `row` marks as valid."""
    index = {code: i for i, code in enumerate(codes)}
    if row[index[A_TRANSFER]]:
        return index[A_TRANSFER]
    if row[index[A_MINE]]:
        return index[A_MINE]

    home, resource = rescue_fields(enc)
    target = home if cargo > 0 else resource
    n = enc.n
    best, best_dist = None, None
    for code, (dx, dy) in MOVE_DELTAS.items():
        i = index[code]
        d = target[(x + dx) % n, (y + dy) % n]
        if row[i] and (best_dist is None or d < best_dist):
            best, best_dist = i, d
    if best is not None:
        return best
    return int(np.flatnonzero(row)[0])          # no move possible: any valid action


def rescue_fields(enc) -> tuple[np.ndarray, np.ndarray]:
    """Path distances to our habitat and to the nearest known ice/ore,
    computed once per step and only when a rover needs them."""
    if getattr(enc, "_rescue_step", None) != enc.step:
        passable = (enc.terrain != CRATER) & ~enc.blocked
        resources = (enc.terrain == ICE) | (enc.terrain == ORE)
        if not resources.any():
            resources = enc.terrain == UNSEEN   # explore instead
        enc._rescue_fields = (torus_bfs(enc.own_habitat, passable),
                              torus_bfs(resources, passable))
        enc._rescue_step = enc.step
    return enc._rescue_fields


def spawn_mask(enc) -> np.ndarray:
    """[wait, spawn]: waiting is always allowed; spawning needs metal,
    a free rover slot (at most 16 rovers) and a habitat with a free tile."""
    can_spawn = (enc.metal >= enc.p["cost_rover_metal"]
                 and enc.own_live.sum() < enc.max_units
                 and spawn_habitat(enc) is not None)
    return np.array([True, can_spawn], dtype=bool)


# ----------------------------------------------------------------------
# translation to engine commands
# ----------------------------------------------------------------------

def translate(enc, choices: np.ndarray, action_set: str, spawn_choice: int, cfg):
    """Turn the policy's choices into the engine's action dict.

    Returns (actions, issued): `issued` maps each live slot to the engine
    code that was really sent (a build without a free tile becomes noop)."""
    codes = ACTION_SETS[action_set]
    units = np.zeros((enc.max_units, 3), dtype=np.int64)
    issued = {}

    metal, water = enc.metal, enc.water     # what is still unspent this step
    buildings = n_buildings(enc)            # buildings owned, plus those started now
    free = free_tiles(enc)
    reserved: set[tuple[int, int]] = set()  # build tiles claimed this step

    for slot in np.flatnonzero(enc.own_live):
        code = codes[int(choices[slot])]
        x, y = enc.own_pos[slot]

        if code in BUILD_TYPE:
            btype = BUILD_TYPE[code]
            target = find_build_tile(enc, x, y, btype, free, reserved)
            if (target is None or enc.stage < MIN_STAGE[btype]
                    or buildings >= enc.max_buildings
                    or not can_afford(enc, btype, metal, water)):
                code = A_NOOP                # nothing useful to build here
            else:
                (dx, dy), tiles = target
                units[slot] = (code, dx, dy)
                reserved.update(tiles)
                metal_cost, water_cost = building_cost(enc, btype)
                metal -= metal_cost
                water -= water_cost
                buildings += 1
                issued[int(slot)] = code
                continue

        units[slot] = (code, 0, 0)
        issued[int(slot)] = code

    # spawning happens after building in the engine, so use the metal left
    spawn = np.zeros(enc.max_buildings, dtype=np.int64)
    if cfg.spawn == "scripted":
        wants_spawn = scripted_spawn(enc, cfg)
    else:
        wants_spawn = spawn_choice == 1
    habitat_slot = spawn_habitat(enc)
    if (wants_spawn and metal >= enc.p["cost_rover_metal"]
            and enc.own_live.sum() < enc.max_units and habitat_slot is not None):
        spawn[habitat_slot] = 1
        issued["spawn"] = 1

    return {"units": units, "spawn": spawn}, issued


def scripted_spawn(enc, cfg) -> bool:
    """The baseline's rule: spawn while the team has fewer than
    `spawn_target` rovers and at least 25 metal (rover cost + 15)."""
    target = min(cfg.spawn_target, enc.max_units)
    return enc.own_live.sum() < target and enc.metal >= enc.p["cost_rover_metal"] + 15


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------

def n_buildings(enc) -> int:
    """Number of buildings the team owns (all types)."""
    return sum(enc.own_counts.values())


def free_tiles(enc) -> np.ndarray:
    """Visible plain tiles with no building and no unit."""
    return ((enc.terrain_now == PLAIN) & (enc.own_building < 0)
            & (enc.enemy_building < 0) & ~enc.occupied)


def find_build_tile(enc, x: int, y: int, btype: int, free: np.ndarray, reserved: set):
    """First neighbouring tile where `btype` fits, or None.
    Returns ((dx, dy), covered_tiles). A habitat covers 2x2 tiles and may
    not cross the map edge (an engine rule)."""
    n = enc.n
    span = HABITAT_SPAN if btype == HABITAT else [(0, 0)]

    for dx, dy in NEIGHBOURS8:
        ax, ay = (x + dx) % n, (y + dy) % n
        tiles = [(ax + ox, ay + oy) for ox, oy in span]
        if all(tx < n and ty < n and free[tx, ty] and (tx, ty) not in reserved
               for tx, ty in tiles):
            return (dx, dy), tiles
    return None


def building_cost(enc, btype: int) -> tuple[int, int]:
    metal_key, water_key = COST_KEYS[btype]
    return enc.p[metal_key], (enc.p[water_key] if water_key else 0)


def can_afford(enc, btype: int, metal: int, water: int) -> bool:
    metal_cost, water_cost = building_cost(enc, btype)
    return metal >= metal_cost and water >= water_cost


def near_own_habitat(enc, x: int, y: int) -> bool:
    """Transfer works within distance 1 (all 8 neighbours) of an own habitat tile."""
    n = enc.n
    return any(enc.own_habitat[(x + ax) % n, (y + ay) % n]
               for ax in (-1, 0, 1) for ay in (-1, 0, 1))


def spawn_habitat(enc):
    """Building slot of the first own habitat that has a tile without a unit."""
    for slot, tiles in enc.habitat_slots:
        if any(not enc.occupied[x, y] for x, y in tiles):
            return slot
    return None
