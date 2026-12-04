"""Engine codes and the action sets of the agent.

The numbers match akaiwa/params.py. They are copied here so that the
submission bundle only needs numpy and torch at inference time.
"""

# terrain codes (-1 = not visible this step)
UNSEEN, PLAIN, ICE, ORE, CRATER, DUST = -1, 0, 1, 2, 3, 4

# building type codes
HABITAT, SOLAR, GREENHOUSE, ATMO = 0, 1, 2, 3

# engine action codes: a rover action is [code, dx, dy]
A_NOOP, A_NORTH, A_EAST, A_SOUTH, A_WEST = 0, 1, 2, 3, 4
A_MINE, A_TRANSFER, A_BEAM = 5, 6, 7
A_BUILD_SOLAR, A_BUILD_GREENHOUSE, A_BUILD_HABITAT, A_BUILD_ATMO = 8, 9, 10, 11

MOVE_DELTAS = {A_NORTH: (0, -1), A_EAST: (1, 0), A_SOUTH: (0, 1), A_WEST: (-1, 0)}
BUILD_TYPE = {A_BUILD_SOLAR: SOLAR, A_BUILD_GREENHOUSE: GREENHOUSE,
              A_BUILD_HABITAT: HABITAT, A_BUILD_ATMO: ATMO}
MIN_STAGE = {SOLAR: 1, GREENHOUSE: 2, HABITAT: 2, ATMO: 3}
# (metal key, water key) in revealed_params; None = no water cost
COST_KEYS = {
    SOLAR: ("cost_solar_metal", None),
    GREENHOUSE: ("cost_greenhouse_metal", "cost_greenhouse_water"),
    HABITAT: ("cost_habitat_metal", "cost_habitat_water"),
    ATMO: ("cost_atmo_metal", "cost_atmo_water"),
}

# The policy chooses an index into one of these tuples; the tuple maps the
# index to an engine code. "base10" is the PPO baseline's action set,
# "full11" adds building an extra habitat.
ACTION_SETS = {
    "base10": (A_NOOP, A_NORTH, A_EAST, A_SOUTH, A_WEST, A_MINE, A_TRANSFER,
               A_BUILD_SOLAR, A_BUILD_GREENHOUSE, A_BUILD_ATMO),
    "full11": (A_NOOP, A_NORTH, A_EAST, A_SOUTH, A_WEST, A_MINE, A_TRANSFER,
               A_BUILD_SOLAR, A_BUILD_GREENHOUSE, A_BUILD_HABITAT, A_BUILD_ATMO),
}

# order in which a build action tries the 8 neighbouring tiles (as baseline)
NEIGHBOURS8 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
HABITAT_SPAN = [(0, 0), (1, 0), (0, 1), (1, 1)]
