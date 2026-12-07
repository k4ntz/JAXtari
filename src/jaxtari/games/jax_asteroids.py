import os
from functools import partial
from typing import NamedTuple, Tuple, Dict, Any, Optional
import jax.lax
from flax import struct
import jax.numpy as jnp
import chex
import jaxtari.spaces as spaces

from jaxtari.renderers import JAXGameRenderer
from jaxtari.rendering import jax_rendering_utils as render_utils
from jaxtari.environment import JaxEnvironment, JaxtariAction as Action, ObjectObservation
from jaxtari.modification import AutoDerivedConstants

def _create_static_procedural_sprites() -> dict:
    """Creates procedural sprites that don't depend on dynamic values."""
    # Create a procedural sprite for the wall color to ensure it's in the palette
    wall_color_rgba = jnp.array([0, 0, 0, 255], dtype=jnp.uint8).reshape(1, 1, 4)
    return {
        'wall_color': wall_color_rgba,
    }

def _get_default_asset_config() -> tuple:
    """
    Returns the default declarative asset manifest for Asteroids.
    Kept immutable (tuple of dicts) to fit NamedTuple defaults.
    """
    static_procedural = _create_static_procedural_sprites()
    
    # --- Player Sprites ---
    # Load player rotation and death sprites into the same group for uniform padding
    player_files = [f'player_pos{i}.npy' for i in range(16)] + [f'death_player{i}.npy' for i in range(3)]
    
    # --- Asteroid Sprites ---
    # Load all asteroid variations and their death animations into one group for padding
    asteroid_files = []
    for size in ['big1', 'big2', 'medium', 'small']:
        for color in ['brown', 'grey', 'lightblue', 'lightyellow', 'pink', 'purple', 'red', 'yellow']:
            asteroid_files.append(f'asteroid_{size}_{color}.npy')
    for size in ['big', 'medium', 'small']:
        for color in ['pink', 'yellow']:
            asteroid_files.append(f'death_{size}_{color}.npy')
    
    config = (
        {'name': 'background', 'type': 'background', 'file': 'background.npy'},
        {'name': 'player_group', 'type': 'group', 'files': player_files},
        {'name': 'digits', 'type': 'digits', 'pattern': '{}.npy'},
        {'name': 'missile1', 'type': 'single', 'file': 'missile1.npy'},
        {'name': 'missile2', 'type': 'single', 'file': 'missile2.npy'},
        {'name': 'asteroid_group', 'type': 'group', 'files': asteroid_files},
    )
    
    # Add static procedural sprites
    config = config + tuple(
        {'name': name, 'type': 'procedural', 'data': data}
        for name, data in static_procedural.items()
    )
    
    return config

def _get_initial_asteroid_states() -> chex.Array:
    """
    Returns the initial asteroid states array.
    Calculated outside of AsteroidsConstants to avoid referencing class attributes in defaults.
    """
    # Default constant values (matching AsteroidsConstants defaults)
    INACTIVE = 0
    LARGE_1 = 1
    LARGE_2 = 2
    BROWN = 0
    GREY = 1
    
    return jnp.array([
        [36, 24, 1, LARGE_2, BROWN],
        [124, 153, 3, LARGE_2, GREY],
        [48, 148, 1, LARGE_1, GREY],
        [126, 26, 3, LARGE_1, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY],
        [0, 0, 0, INACTIVE, GREY]
    ])

class AsteroidsConstants(AutoDerivedConstants):
    # Constants for game environment
    WIDTH: int = struct.field(pytree_node=False, default=160)
    HEIGHT: int = struct.field(pytree_node=False, default=210)

    # Player position can be "in between" pixels.
    # This is not visible on screen but relevant for calculation.
    # Internal representations of the player position must first be converted to screen coordinates.
    # A change of a coordinate value of this internal position by any value below 256
    # might not be visible in game if no pixel-boundary is crossed with said change.

    # Object sizes (width, height)
    PLAYER_SIZE: Tuple[int, int] = struct.field(pytree_node=False, default=(5, 10))
    MISSILE_SIZE: Tuple[int, int] = struct.field(pytree_node=False, default=(1, 2))
    ASTEROID_SIZE_L: Tuple[int, int] = struct.field(pytree_node=False, default=(16, 28))
    ASTEROID_SIZE_M: Tuple[int, int] = struct.field(pytree_node=False, default=(8, 15))
    ASTEROID_SIZE_S: Tuple[int, int] = struct.field(pytree_node=False, default=(4, 8))

    # Asteroid color and size constants
    BROWN: int = struct.field(pytree_node=False, default=0) # 180, 122, 48
    GREY: int = struct.field(pytree_node=False, default=1) # 214, 214, 214 
    LIGHT_BLUE: int = struct.field(pytree_node=False, default=2) # 117, 181, 239
    LIGHT_YELLOW: int = struct.field(pytree_node=False, default=3) # 187, 187, 53
    PINK: int = struct.field(pytree_node=False, default=4) # 184, 70, 162
    PURPLE: int = struct.field(pytree_node=False, default=5) # 104, 72, 198
    RED: int = struct.field(pytree_node=False, default=6) # 184, 50, 50
    YELLOW: int = struct.field(pytree_node=False, default=7) # 136, 146, 62

    INACTIVE: int = struct.field(pytree_node=False, default=0)
    LARGE_1: int = struct.field(pytree_node=False, default=1)
    LARGE_2: int = struct.field(pytree_node=False, default=2)
    MEDIUM: int = struct.field(pytree_node=False, default=3)
    SMALL: int = struct.field(pytree_node=False, default=4)

    # Start positions
    INITIAL_PLAYER_ROTATION: int = struct.field(pytree_node=False, default=0)
    INITIAL_ASTEROID_STATES: jnp.ndarray = struct.field(pytree_node=False, default_factory=_get_initial_asteroid_states)

    # Rendering constants
    WALL_COLOR: Tuple[int, int, int] = struct.field(pytree_node=False, default=(0, 0, 0))
    WALL_TOP_HEIGHT: int = struct.field(pytree_node=False, default=18)
    WALL_BOTTOM_HEIGHT: int = struct.field(pytree_node=False, default=15)

    # Game constants
    STARTING_LIVES: int = struct.field(pytree_node=False, default=4)
    POINTS_PER_LIFE: int = struct.field(pytree_node=False, default=5000)
    MAX_LIVES: int = struct.field(pytree_node=False, default=9)
    MAX_SCORE: int = struct.field(pytree_node=False, default=100000)
    SAFE_ZONE: Tuple[int, int] = struct.field(pytree_node=False, default=(20, 34))
    MIN_ENTITY_X: int = struct.field(pytree_node=False, default=0)

    # Player constants
    MAX_PLAYER_SPEED: int = struct.field(pytree_node=False, default=60 * 256 - 1)
    MIN_PLAYER_X: int = struct.field(pytree_node=False, default=0)

    # --- DERIVED CONSTANTS (Converted to Optional Fields) ---
    INITIAL_PLAYER_X: Optional[int] = struct.field(pytree_node=False, default=None)
    INITIAL_PLAYER_Y: Optional[int] = struct.field(pytree_node=False, default=None)
    
    MAX_ENTITY_X: Optional[int] = struct.field(pytree_node=False, default=None)
    MAX_ENTITY_Y: Optional[int] = struct.field(pytree_node=False, default=None)
    MIN_ENTITY_Y: Optional[int] = struct.field(pytree_node=False, default=None)
    
    MAX_PLAYER_X: Optional[int] = struct.field(pytree_node=False, default=None)
    MAX_PLAYER_Y: Optional[int] = struct.field(pytree_node=False, default=None)
    MIN_PLAYER_Y: Optional[int] = struct.field(pytree_node=False, default=None)

    # --- OTHER CONSTANTS ---
    RESPAWN_DELAY: int = struct.field(pytree_node=False, default=136)
    H_SPACE_DELAY: int = struct.field(pytree_node=False, default=62)
    H_SPACE_COOLDOWN: int = struct.field(pytree_node=False, default=2)
    ACCEL_PER_ROTATION: chex.Array = struct.field(pytree_node=False, default_factory=lambda: jnp.array([
        (0, -64),
        (-25, -59),
        (-45, -45),
        (-59, -25),
        (-64, 0),
        (-59, 25),
        (-45, 45),
        (-25, 59),
        (0, 64),
        (25, 59),
        (45, 45),
        (59, 25),
        (64, 0),
        (59, -25),
        (45, -45),
        (25, -59)
    ]))

    # Missile constants
    MISSILE_LIFESPAN: int = struct.field(pytree_node=False, default=24)
    MISSILE_OFFSET_PER_ROTATION: chex.Array = struct.field(pytree_node=False, default_factory=lambda: jnp.array([
        (0, 1),
        (-1, 0),
        (-3, 0),
        (-3, 2),
        (-4, 3),
        (-3, 4),
        (-3, 6),
        (-1, 6),
        (0, 7),
        (2, 6),
        (4, 6),
        (4, 4),
        (5, 3),
        (4, 2),
        (4, 0),
        (2, 0)
        ]))
    MISSILE_SPEED_PER_ROTATION: chex.Array = struct.field(pytree_node=False, default_factory=lambda: jnp.array([
        (0, -4),
        (-1, -3),
        (-3, -3),
        (-3, -1),
        (-4, 0),
        (-3, 1),
        (-3, 3),
        (-1, 3),
        (0, 4),
        (1, 3),
        (3, 3),
        (3, 1),
        (4, 0),
        (3, -1),
        (3, -3),
        (1, -3)
    ]))

    # Asteroid constants
    ASTEROID_SPEED: Tuple[int, int] = struct.field(pytree_node=False, default=(2, 1))
    
    # Derived Asteroid Borders
    ASTEROID_BORDER_LEFT: Optional[int] = struct.field(pytree_node=False, default=None)
    ASTEROID_BORDER_RIGHT: Optional[int] = struct.field(pytree_node=False, default=None)
    
    MAX_NUMBER_OF_ASTEROIDS: int = struct.field(pytree_node=False, default=17)
    NEW_ASTEROIDS_COUNT: int = struct.field(pytree_node=False, default=6)

    # Asset config baked into constants (immutable default) for asset overrides
    ASSET_CONFIG: tuple = struct.field(pytree_node=False, default=_get_default_asset_config())

    def compute_derived(self):
        """
        Compute derived constants safely, handling nested dependencies.
        """
        # --- LEVEL 1 RESOLUTION: Resolve 'Middle' Dependencies first ---
        
        # 1. Resolve MAX_ENTITY_X
        # Logic: If user manually set it (self.MAX_ENTITY_X is not None), respect it.
        #        Otherwise, calculate it from WIDTH.
        if self.MAX_ENTITY_X is not None:
            _max_entity_x = self.MAX_ENTITY_X
        else:
            _max_entity_x = self.WIDTH - 1

        # --- LEVEL 2 RESOLUTION: Calculate Dependent Constants ---

        return {
            # Standard independent calculations
            'INITIAL_PLAYER_X': 10240,
            'INITIAL_PLAYER_Y': 12800,
            
            # Return the resolved Level 1 value
            'MAX_ENTITY_X': int(_max_entity_x),
            
            # Use the local variable for calculations dependent on Level 1
            'ASTEROID_BORDER_LEFT': int(self.MIN_ENTITY_X + (_max_entity_x - self.MIN_ENTITY_X)/3),
            'ASTEROID_BORDER_RIGHT': int(_max_entity_x - (_max_entity_x - self.MIN_ENTITY_X)/3),
            
            # ... rest of your constants
            'MAX_ENTITY_Y': int(self.HEIGHT - self.WALL_BOTTOM_HEIGHT),
            'MIN_ENTITY_Y': int(self.WALL_TOP_HEIGHT),
            'MAX_PLAYER_X': int((self.WIDTH * 256 - 1)/2),
            'MAX_PLAYER_Y': int(((self.HEIGHT - self.WALL_BOTTOM_HEIGHT) * 256 - 1)/2),
            'MIN_PLAYER_Y': int((self.WALL_TOP_HEIGHT * 256 - 1)/2),
        }

# immutable state container
class AsteroidsState(struct.PyTreeNode):

    player_x: chex.Array
    player_y: chex.Array
    player_speed_x: chex.Array
    player_speed_y: chex.Array
    player_rotation: chex.Array

    missile_states: chex.Array # (2, 6) array with (x, y, speed_x, speed_y, rotation, lifespan) for each missile
    asteroid_states: chex.Array # (17, 5) array with (x, y, rotation, size, color) for each asteroid

    missile_rdy: chex.Array # tracks whether the player can fire a missile
    colliding_asteroids: chex.Array # (3, 3) array with (index, size, animation_color) for each asteroid

    score: chex.Array
    lives: chex.Array
    respawn_timer: chex.Array # used to delay player reset after losing a life

    side_step_counter: chex.Array # tracks when asteroids perform movement on the x-axis
    step_counter: chex.Array
    rng_key: chex.PRNGKey

class AsteroidsObservation(struct.PyTreeNode):
    player: ObjectObservation # (x, y, width, height, active, visual_id, orientation)
    missiles: ObjectObservation  # shape (2, 6) - 2 missiles, each with (x, y, width, height, rotation, active)
    asteroids: ObjectObservation # shape (17, 6) - 17 asteroids, each with (x, y, width, height, rotation, active)

    score: jnp.ndarray
    lives: jnp.ndarray

class AsteroidsInfo(struct.PyTreeNode):
    score: chex.Array
    step_counter: chex.Array

class JaxAsteroids(JaxEnvironment[AsteroidsState, AsteroidsObservation, AsteroidsInfo, AsteroidsConstants]):
    # Minimal ALE action set (from scripts/action_space_helper.py)
    ACTION_SET: jnp.ndarray = jnp.array(
        [
            Action.NOOP,
            Action.FIRE,
            Action.UP,
            Action.RIGHT,
            Action.LEFT,
            Action.DOWN,
            Action.UPRIGHT,
            Action.UPLEFT,
            Action.UPFIRE,
            Action.RIGHTFIRE,
            Action.LEFTFIRE,
            Action.DOWNFIRE,
            Action.UPRIGHTFIRE,
            Action.UPLEFTFIRE,
        ],
        dtype=jnp.int32,
    )

    def __init__(self, consts: AsteroidsConstants = None):
        consts = consts or AsteroidsConstants()
        super().__init__(consts)
        self.obs_size = 1*6 + 2*6 + self.consts.MAX_NUMBER_OF_ASTEROIDS*6 + 2
        self.renderer = AsteroidsRenderer(consts)

    @partial(jax.jit, static_argnums=(0,))
    def decel_func(self, speed):
        """
        Calculates the resistance applied to the player when not using thrusters
        """
        return -(2*(jnp.sign(speed)*(jnp.abs(speed)//256)) + 2 * jnp.sign(speed))

    @partial(jax.jit, static_argnums=(0,))
    def speed_func(self, speed):
        """
        Converts speed values in memory to speed in sub-pixels per step
        """
        return jnp.sign(speed)*(jnp.abs(speed)//32)

    @partial(jax.jit, static_argnums=(0,))
    def final_pos(self, min_pos, max_pos, pos):
        """
        Handles wrap-around
        """
        return ((pos - min_pos)%(max_pos - min_pos)) + min_pos

    @partial(jax.jit, static_argnums=(0,))
    def player_step(
        self,
        state_player_x,
        state_player_y,
        state_player_speed_x,
        state_player_speed_y,
        state_player_rotation,
        action,
        state_respawn_timer,
        rng_key
    ):
        # get pressed buttons
        left = jnp.logical_or(
            jnp.logical_or(action == Action.LEFT, action == Action.LEFTFIRE),
            jnp.logical_or(action == Action.UPLEFT, action == Action.UPLEFTFIRE))
        right = jnp.logical_or(
            jnp.logical_or(action == Action.RIGHT, action == Action.RIGHTFIRE),
            jnp.logical_or(action == Action.UPRIGHT, action == Action.UPRIGHTFIRE))
        up = jnp.logical_or(
            jnp.logical_or(
                jnp.logical_or(action == Action.UP, action == Action.UPRIGHT),
                jnp.logical_or(action == Action.UPLEFT, action == Action.UPFIRE)),
            jnp.logical_or(action == Action.UPRIGHTFIRE, action == Action.UPLEFTFIRE))
        down = jnp.logical_or(action == Action.DOWN, action == Action.DOWNFIRE)

        player_x = state_player_x
        player_y = state_player_y
        player_speed_x = state_player_speed_x
        player_speed_y = state_player_speed_y
        player_rotation = state_player_rotation

        # rotate player left
        player_rotation = jax.lax.cond(
            left,
            lambda: (player_rotation+1)%16,
            lambda: player_rotation
        )

        # rotate player right
        player_rotation = jax.lax.cond(
            right,
            lambda: (player_rotation-1)%16,
            lambda: player_rotation
        )

        # get resistance for movement without thrusters
        decel_x = self.decel_func(player_speed_x)
        decel_y = self.decel_func(player_speed_y)

        # get acceleration for movement with thrusters
        accel_x = self.consts.ACCEL_PER_ROTATION[state_player_rotation][0]
        accel_y = self.consts.ACCEL_PER_ROTATION[state_player_rotation][1]

        # determine whether thrusters affect speed on the corresponding axis
        adj_speed_x = jnp.logical_and(
            jnp.logical_and(up, jnp.abs(player_speed_x + accel_x) < self.consts.MAX_PLAYER_SPEED),
            jnp.logical_not(player_rotation%8 == 0))
        adj_speed_y = jnp.logical_and(
            jnp.logical_and(up, jnp.abs(player_speed_y + accel_y) < self.consts.MAX_PLAYER_SPEED),
            jnp.logical_not((player_rotation-4)%8 == 0))

        # calculate new player speed
        player_speed_x = jax.lax.cond(
            adj_speed_x,
            lambda: player_speed_x + accel_x,
            lambda: player_speed_x
        )
        player_speed_x = jax.lax.cond(
            jnp.logical_and(jnp.logical_not(adj_speed_x), jnp.abs(player_speed_x) > jnp.abs(decel_x)),
            lambda: player_speed_x + decel_x,
            lambda: player_speed_x
        )
        player_speed_x = jax.lax.cond(
            jnp.logical_and(jnp.logical_not(adj_speed_x), jnp.abs(player_speed_x) <= jnp.abs(decel_x)),
            lambda: 0,
            lambda: player_speed_x
        )

        player_speed_y = jax.lax.cond(
            adj_speed_y,
            lambda: player_speed_y + accel_y,
            lambda: player_speed_y
        )
        player_speed_y = jax.lax.cond(
            jnp.logical_and(jnp.logical_not(adj_speed_y), jnp.abs(player_speed_y) > jnp.abs(decel_y)),
            lambda: player_speed_y + decel_y,
            lambda: player_speed_y
        )
        player_speed_y = jax.lax.cond(
            jnp.logical_and(jnp.logical_not(adj_speed_y), jnp.abs(player_speed_y) <= jnp.abs(decel_y)),
            lambda: 0,
            lambda: player_speed_y
        )

        # calculate the change in position depending on the new speed
        displace_x = self.speed_func(player_speed_x)
        displace_y = self.speed_func(player_speed_y)

        # calculate new player position
        player_x = jnp.int32(self.final_pos(self.consts.MIN_PLAYER_X, self.consts.MAX_PLAYER_X, player_x + displace_x))
        player_y = jnp.int32(self.final_pos(self.consts.MIN_PLAYER_Y, self.consts.MAX_PLAYER_Y, player_y + displace_y))

        # hyperspace
        key, subkey_x = jax.random.split(rng_key)
        key, subkey_y = jax.random.split(rng_key)
        new_player_x = jax.random.randint(subkey_x, [], self.consts.MIN_PLAYER_X, self.consts.MAX_PLAYER_X+1)
        new_player_y = jax.random.randint(subkey_y, [], self.consts.MIN_PLAYER_Y, self.consts.MAX_PLAYER_Y+1)

        respawn_timer, player_x, player_y, player_speed_x, player_speed_y = jax.lax.cond(
            jnp.logical_and(down, state_respawn_timer == 0),
            lambda: (self.consts.RESPAWN_DELAY+1, new_player_x, new_player_y, 0, 0),
            lambda: (state_respawn_timer, player_x, player_y, player_speed_x, player_speed_y),
        )

        return jax.lax.cond(
            state_respawn_timer <= 0,
            lambda: (player_x, player_y, player_speed_x, player_speed_y,
                     player_rotation, respawn_timer, key),
            lambda: (state_player_x, state_player_y, state_player_speed_x, state_player_speed_y,
                     state_player_rotation, state_respawn_timer, rng_key)
        )

    @partial(jax.jit, static_argnums=(0,))
    def to_screen_pos(self, player_pos):
        """
        Converts a subpixel position to a screen position
        """
        return jnp.sign(player_pos)*(jnp.abs(player_pos)//256)*2

    @partial(jax.jit, static_argnums=(0,))
    def missile_step(
        self,
        asteroids_state,
        cur_player_x,
        cur_player_y,
        player_speed_x,
        player_speed_y,
        cur_player_rotation,
        action,
        player_active
    ):
        # get pressed buttons
        space = jnp.logical_or(jnp.logical_or(
                            jnp.logical_or(action == Action.FIRE, action == Action.UPFIRE),
                            jnp.logical_or(action == Action.LEFTFIRE, action == Action.RIGHTFIRE)),
                            jnp.logical_or(jnp.logical_or(action == Action.DOWNFIRE, action == Action.UPLEFTFIRE),
                            action == Action.UPRIGHTFIRE))

        missile_rdy = asteroids_state.missile_rdy
        missile_1_state = asteroids_state.missile_states[0]
        missile_2_state = asteroids_state.missile_states[1]

        # update missile positions
        missile_1_state = jax.lax.cond(
            missile_1_state[5] > 0,
            lambda: jnp.array([self.final_pos(self.consts.MIN_ENTITY_X, self.consts.MAX_ENTITY_X, missile_1_state[0] + missile_1_state[2]), 
                                 self.final_pos(self.consts.MIN_ENTITY_Y, self.consts.MAX_ENTITY_Y, missile_1_state[1] + missile_1_state[3]), 
                                 missile_1_state[2], missile_1_state[3], missile_1_state[4], missile_1_state[5]-1]),
            lambda: jnp.array([0, 0, 0, 0, 0, 0])
        )

        missile_2_state = jax.lax.cond(
            missile_2_state[5] > 0,
            lambda: jnp.array([self.final_pos(self.consts.MIN_ENTITY_X, self.consts.MAX_ENTITY_X, missile_2_state[0] + missile_2_state[2]), 
                                 self.final_pos(self.consts.MIN_ENTITY_Y, self.consts.MAX_ENTITY_Y, missile_2_state[1] + missile_2_state[3]),
                                 missile_2_state[2], missile_2_state[3], missile_2_state[4], missile_2_state[5]-1]),
            lambda: jnp.array([0, 0, 0, 0, 0, 0])
        )

        # initialize missiles on shot
        init_1 = jnp.logical_and(jnp.logical_and(missile_1_state[5] == 0, space), missile_rdy)
        init_2 = jnp.logical_and(jnp.logical_and(jnp.logical_and(jnp.logical_not(init_1), missile_2_state[5] == 0), space), missile_rdy)
        missile_1_state = jax.lax.cond(
            jnp.logical_and(init_1, player_active),
            lambda: jnp.array([self.final_pos(self.consts.MIN_ENTITY_X,
                                                self.consts.MAX_ENTITY_X,
                                                self.to_screen_pos(cur_player_x) + self.consts.MISSILE_OFFSET_PER_ROTATION[cur_player_rotation][0]),
                                 self.final_pos(self.consts.MIN_ENTITY_Y,
                                                self.consts.MAX_ENTITY_Y,
                                                self.to_screen_pos(cur_player_y) + self.consts.MISSILE_OFFSET_PER_ROTATION[cur_player_rotation][1]),
                                self.to_screen_pos(self.speed_func(player_speed_x)) + self.consts.MISSILE_SPEED_PER_ROTATION[cur_player_rotation][0],
                                self.to_screen_pos(self.speed_func(player_speed_y)) + self.consts.MISSILE_SPEED_PER_ROTATION[cur_player_rotation][1],
                                cur_player_rotation, self.consts.MISSILE_LIFESPAN]),
            lambda: missile_1_state
        )

        missile_2_state = jax.lax.cond(
            jnp.logical_and(init_2, player_active),
            lambda: jnp.array([self.final_pos(self.consts.MIN_ENTITY_X,
                                                self.consts.MAX_ENTITY_X,
                                                self.to_screen_pos(cur_player_x) + self.consts.MISSILE_OFFSET_PER_ROTATION[cur_player_rotation][0]),
                                 self.final_pos(self.consts.MIN_ENTITY_Y,
                                                self.consts.MAX_ENTITY_Y,
                                                self.to_screen_pos(cur_player_y) + self.consts.MISSILE_OFFSET_PER_ROTATION[cur_player_rotation][1]),
                                self.to_screen_pos(self.speed_func(player_speed_x)) + self.consts.MISSILE_SPEED_PER_ROTATION[cur_player_rotation][0],
                                self.to_screen_pos(self.speed_func(player_speed_y)) + self.consts.MISSILE_SPEED_PER_ROTATION[cur_player_rotation][1],
                                cur_player_rotation, self.consts.MISSILE_LIFESPAN]),
            lambda: missile_2_state
        )

        missile_rdy = jnp.logical_and(jnp.logical_not(jnp.logical_or(init_1, init_2)), jnp.logical_not(space))

        return jnp.array([missile_1_state, missile_2_state]), missile_rdy

    @partial(jax.jit, static_argnums=(0,))
    def asteroids_step(self, asteroids_state: AsteroidsState):
        asteroid_states = asteroids_state.asteroid_states
        side_step_counter = asteroids_state.side_step_counter

        rng_key, subkey = jax.random.split(asteroids_state.rng_key)
        counter_step = jax.random.randint(subkey, [], 7, 10)

        # perform movement on the x-axis if side_step_counter reaches 0
        side_step = jnp.logical_and(side_step_counter <= counter_step, side_step_counter != 0)
        side_step_counter = jax.lax.cond(
            side_step_counter < counter_step,
            lambda: 115 + side_step_counter - counter_step,
            lambda: side_step_counter - counter_step
        )

        # Index corresponds to rotation:
        # 0=(+x,+y), 1=(-x,+y), 2=(-x,-y), 3=(+x,-y)
        dx = jnp.array([
            self.consts.ASTEROID_SPEED[0],
            -self.consts.ASTEROID_SPEED[0],
            -self.consts.ASTEROID_SPEED[0],
            self.consts.ASTEROID_SPEED[0],
        ])
        dy = jnp.array([
            self.consts.ASTEROID_SPEED[1],
            self.consts.ASTEROID_SPEED[1],
            -self.consts.ASTEROID_SPEED[1],
            -self.consts.ASTEROID_SPEED[1],
        ])

        def update_single_asteroid(ast_state):
            x = ast_state[0]
            y = ast_state[1]
            rot = ast_state[2]
            size = ast_state[3]
            color = ast_state[4]

            vel_x = dx[rot]
            vel_y = dy[rot]

            new_x_raw = x + jnp.where(side_step, vel_x, 0)
            new_y_raw = y + vel_y

            new_x = self.final_pos(self.consts.MIN_ENTITY_X, self.consts.MAX_ENTITY_X, new_x_raw)
            new_y = self.final_pos(self.consts.MIN_ENTITY_Y, self.consts.MAX_ENTITY_Y, new_y_raw)

            updated_ast = jnp.array([new_x, new_y, rot, size, color])
            return jnp.where(size != self.consts.INACTIVE, updated_ast, ast_state)

        new_asteroid_states = jax.vmap(update_single_asteroid)(asteroid_states)

        return new_asteroid_states, side_step_counter, rng_key

    @partial(jax.jit, static_argnums=(0,))
    def entities_collide(
        self, 
        e1_x: chex.Array,
        e1_y: chex.Array,
        e1_w: chex.Array,
        e1_h: chex.Array,
        e2_x: chex.Array,
        e2_y: chex.Array,
        e2_w: chex.Array,
        e2_h: chex.Array,
    ) -> chex.Array:
        """
        Checks whether two entities are colliding
        """
        overlap_start_x = jnp.maximum(e1_x, e2_x)
        overlap_end_x = jnp.minimum(e1_x + e1_w, e2_x + e2_w)
        overlap_start_y = jnp.maximum(e1_y, e2_y)
        overlap_end_y = jnp.minimum(e1_y + e1_h, e2_y + e2_h)

        return jnp.logical_and(overlap_start_x < overlap_end_x, overlap_start_y < overlap_end_y)

    @partial(jax.jit, static_argnums=(0,))
    def player_hit(self, player_x, player_y, player_active, asteroid_states) -> int:
        """
        Returns index of asteroid hit by player (or -1 if no asteroid is hit)
        using fully vectorized broadcast collisions.
        """
        w_map = jnp.array(
            [
                0,
                self.consts.ASTEROID_SIZE_L[0],
                self.consts.ASTEROID_SIZE_L[0],
                self.consts.ASTEROID_SIZE_M[0],
                self.consts.ASTEROID_SIZE_S[0],
            ]
        )
        h_map = jnp.array(
            [
                0,
                self.consts.ASTEROID_SIZE_L[1],
                self.consts.ASTEROID_SIZE_L[1],
                self.consts.ASTEROID_SIZE_M[1],
                self.consts.ASTEROID_SIZE_S[1],
            ]
        )

        ast_x = asteroid_states[:, 0]
        ast_y = asteroid_states[:, 1]
        ast_sizes = asteroid_states[:, 3]
        ast_w = w_map[ast_sizes]
        ast_h = h_map[ast_sizes]

        collisions = self.entities_collide(
            player_x,
            player_y,
            self.consts.PLAYER_SIZE[0],
            self.consts.PLAYER_SIZE[1],
            ast_x,
            ast_y,
            ast_w,
            ast_h,
        )
        valid_hits = jnp.logical_and(collisions, player_active)
        valid_hits = jnp.logical_and(valid_hits, ast_sizes != self.consts.INACTIVE)
        return jnp.where(jnp.any(valid_hits), jnp.argmax(valid_hits), -1)

    @partial(jax.jit, static_argnums=(0,))
    def missile_hit(
        self,
        missile_1_x,
        missile_1_y,
        missile_1_active,
        missile_2_x,
        missile_2_y,
        missile_2_active,
        asteroid_states
    ):
        """
        Returns indices of asteroids hit by missiles (or -1 if no asteroid is hit)
        using fully vectorized broadcast collisions.
        """
        w_map = jnp.array(
            [
                0,
                self.consts.ASTEROID_SIZE_L[0],
                self.consts.ASTEROID_SIZE_L[0],
                self.consts.ASTEROID_SIZE_M[0],
                self.consts.ASTEROID_SIZE_S[0],
            ]
        )
        h_map = jnp.array(
            [
                0,
                self.consts.ASTEROID_SIZE_L[1],
                self.consts.ASTEROID_SIZE_L[1],
                self.consts.ASTEROID_SIZE_M[1],
                self.consts.ASTEROID_SIZE_S[1],
            ]
        )

        ast_x = asteroid_states[:, 0]
        ast_y = asteroid_states[:, 1]
        ast_sizes = asteroid_states[:, 3]
        ast_w = w_map[ast_sizes]
        ast_h = h_map[ast_sizes]

        m1_collisions = self.entities_collide(
            missile_1_x,
            missile_1_y,
            self.consts.MISSILE_SIZE[0],
            self.consts.MISSILE_SIZE[1],
            ast_x,
            ast_y,
            ast_w,
            ast_h,
        )
        m1_hits = jnp.logical_and(m1_collisions, missile_1_active)
        m1_hits = jnp.logical_and(m1_hits, ast_sizes != self.consts.INACTIVE)
        m1_idx = jnp.where(jnp.any(m1_hits), jnp.argmax(m1_hits), -1)

        m2_collisions = self.entities_collide(
            missile_2_x,
            missile_2_y,
            self.consts.MISSILE_SIZE[0],
            self.consts.MISSILE_SIZE[1],
            ast_x,
            ast_y,
            ast_w,
            ast_h,
        )
        m2_hits = jnp.logical_and(m2_collisions, missile_2_active)
        m2_hits = jnp.logical_and(m2_hits, ast_sizes != self.consts.INACTIVE)
        m2_idx = jnp.where(jnp.any(m2_hits), jnp.argmax(m2_hits), -1)

        return m1_idx, m2_idx

    @partial(jax.jit, static_argnums=(0,))
    def resolve_collisions(
        self,
        player_x_screen,
        player_y_screen,
        player_active,
        missile_states,
        asteroid_states,
        side_step,
        score,
        rng_key: jax.random.PRNGKey,
    ):
        """
        Vectorized collision resolution for player/missiles vs asteroids.
        Returns updated asteroid states, collision metadata, score, hit indices, and rng key.
        """
        p_hit = self.player_hit(player_x_screen, player_y_screen, player_active, asteroid_states)
        m_hit = self.missile_hit(
            missile_states[0][0],
            missile_states[0][1],
            missile_states[0][5] > 0,
            missile_states[1][0],
            missile_states[1][1],
            missile_states[1][5] > 0,
            asteroid_states,
        )
        pre_collision_asteroid_states = asteroid_states

        raw_hit_idx = jnp.array([p_hit, m_hit[0], m_hit[1]])
        display_unique = jnp.array(
            [
                True,
                raw_hit_idx[1] != raw_hit_idx[0],
                (raw_hit_idx[2] != raw_hit_idx[0]) & (raw_hit_idx[2] != raw_hit_idx[1]),
            ]
        )
        display_valid_hits = (raw_hit_idx >= 0) & display_unique

        # Only missile hits should split/award score. Player collision is handled via life loss.
        split_raw_hit_idx = jnp.array([m_hit[0], m_hit[1], -1])
        split_unique = jnp.array(
            [
                True,
                split_raw_hit_idx[1] != split_raw_hit_idx[0],
                False,
            ]
        )
        valid_hits = (split_raw_hit_idx >= 0) & split_unique
        hit_idx = jnp.where(valid_hits, split_raw_hit_idx, -1)
        safe_hit_idx = jnp.maximum(hit_idx, 0)

        display_hit_idx = jnp.where(display_valid_hits, raw_hit_idx, -1)
        safe_display_hit_idx = jnp.maximum(display_hit_idx, 0)

        rng_key, sub_key = jax.random.split(rng_key)
        hit_sizes = jnp.where(display_valid_hits, asteroid_states[safe_display_hit_idx, 3], 0)
        anim_steps = jax.random.randint(sub_key, (3,), 0, 2)
        colliding_asteroids = jnp.stack([display_hit_idx, hit_sizes, anim_steps], axis=-1)

        asteroid_ids = jnp.arange(self.consts.MAX_NUMBER_OF_ASTEROIDS)
        is_hit = jax.vmap(lambda i: jnp.any(valid_hits & (hit_idx == i)))(asteroid_ids)

        rng_key, sk1, sk2, sk3 = jax.random.split(rng_key, 4)
        flip_x = jax.random.randint(sk1, (self.consts.MAX_NUMBER_OF_ASTEROIDS,), 0, 4)
        new_colors = jax.random.randint(sk2, (self.consts.MAX_NUMBER_OF_ASTEROIDS,), 0, 8)
        ghost_colors = jax.random.randint(sk3, (self.consts.MAX_NUMBER_OF_ASTEROIDS,), 0, 8)

        sizes = asteroid_states[:, 3]
        rots = asteroid_states[:, 2]
        xs = asteroid_states[:, 0]
        ys = asteroid_states[:, 1]

        new_sizes = jnp.where(
            (sizes == self.consts.LARGE_1) | (sizes == self.consts.LARGE_2),
            self.consts.MEDIUM,
            jnp.where(sizes == self.consts.MEDIUM, self.consts.SMALL, self.consts.INACTIVE),
        )

        new_rots = jnp.where(flip_x % 2 == 1, jnp.bitwise_xor(rots, 1), rots)
        dx = jnp.array(
            [
                self.consts.ASTEROID_SPEED[0],
                -self.consts.ASTEROID_SPEED[0],
                -self.consts.ASTEROID_SPEED[0],
                self.consts.ASTEROID_SPEED[0],
            ]
        )
        new_xs = xs + jnp.where(side_step, dx[new_rots], 0)

        downgraded_states = jnp.where(
            is_hit[:, None],
            jnp.stack([new_xs, ys, new_rots, new_sizes, new_colors], axis=-1),
            asteroid_states,
        )

        # Match original split rules:
        # - large -> one downgraded medium in-place + one additional medium spawn
        # - medium -> downgraded small in-place only (no additional spawn)
        # - small -> inactive in-place only (no additional spawn)
        needs_spawn = is_hit & (
            (sizes == self.consts.LARGE_1) | (sizes == self.consts.LARGE_2)
        )
        ghost_rots = jnp.where(flip_x >= 2, jnp.bitwise_xor(rots, 1), rots)
        ghost_xs = xs + jnp.where(side_step, dx[ghost_rots], 0)
        ghost_ys = ys + 20
        all_ghosts = jnp.stack([ghost_xs, ghost_ys, ghost_rots, new_sizes, ghost_colors], axis=-1)

        def place_ghost(i, current_states):
            valid_spawn = valid_hits[i] & needs_spawn[safe_hit_idx[i]]
            is_inactive = current_states[:, 3] == self.consts.INACTIVE
            empty_slot_idx = jnp.argmax(is_inactive)
            return jax.lax.cond(
                valid_spawn & jnp.any(is_inactive),
                lambda states: states.at[empty_slot_idx].set(all_ghosts[safe_hit_idx[i]]),
                lambda states: states,
                current_states,
            )

        asteroid_states = jax.lax.fori_loop(0, 3, place_ghost, downgraded_states)
        score = score + self.get_transition_score(pre_collision_asteroid_states, asteroid_states)

        return asteroid_states, colliding_asteroids, score, p_hit, m_hit, rng_key

    @partial(jax.jit, static_argnums=(0,))
    def get_transition_score(self, prev_asteroid_states, new_asteroid_states):
        """
        Computes score from per-index asteroid size transitions.
        This is robust against missed per-hit add_score accumulation.
        """
        prev_sizes = prev_asteroid_states[:, 3]
        new_sizes = new_asteroid_states[:, 3]

        is_large_destroy = ((prev_sizes == self.consts.LARGE_1) | (prev_sizes == self.consts.LARGE_2)) & (new_sizes == self.consts.MEDIUM)
        is_medium_destroy = (prev_sizes == self.consts.MEDIUM) & (new_sizes == self.consts.SMALL)
        is_small_destroy = (prev_sizes == self.consts.SMALL) & (new_sizes == self.consts.INACTIVE)

        return (
            20 * jnp.sum(is_large_destroy.astype(jnp.int32))
            + 50 * jnp.sum(is_medium_destroy.astype(jnp.int32))
            + 100 * jnp.sum(is_small_destroy.astype(jnp.int32))
        )

    @partial(jax.jit, static_argnums=(0,))
    def new_stage(self, player_x, player_y, rng_key: jax.random.PRNGKey):
        """
        Generates new asteroids when a stage is cleared
        """
        def get_new_asteroid_state(i, asteroid_states_and_key):
            key, subkey_x = jax.random.split(asteroid_states_and_key[1])
            key, subkey_y = jax.random.split(key)
            key, subkey_rot = jax.random.split(key)
            key, subkey_color = jax.random.split(key)
            key, subkey_shape = jax.random.split(key)

            # generate x-coordinate for a new asteroid such that the central area of the frame stays clear
            asteroid_x = jax.random.randint(subkey_x, [], self.consts.MIN_ENTITY_X,
                self.consts.ASTEROID_BORDER_LEFT + self.consts.MAX_ENTITY_X - self.consts.ASTEROID_BORDER_RIGHT + 1)
            asteroid_x = jax.lax.cond(
                asteroid_x > self.consts.ASTEROID_BORDER_LEFT,
                lambda: self.consts.ASTEROID_BORDER_RIGHT - self.consts.ASTEROID_BORDER_LEFT + asteroid_x,
                lambda: asteroid_x
            )

            # compute whether the new asteroid overlaps with a safe zone around the player on the x-axis
            overlap_x = (jnp.maximum(self.to_screen_pos(player_x) - self.consts.SAFE_ZONE[0], asteroid_x)
                         < jnp.minimum(
                             self.to_screen_pos(player_x) + self.consts.PLAYER_SIZE[0] + self.consts.SAFE_ZONE[0],
                             asteroid_x + self.consts.ASTEROID_SIZE_L[0]))
            
            # compute how much of a safe zone around the player is in frame on the y-axis
            sz_overlap = (jnp.minimum(self.to_screen_pos(player_y) + self.consts.PLAYER_SIZE[1] + self.consts.SAFE_ZONE[1], self.consts.MAX_ENTITY_Y)
                          - jnp.maximum(self.to_screen_pos(player_y) - self.consts.SAFE_ZONE[1], self.consts.MIN_ENTITY_Y))

            # generate preliminary y-coordinate for a new asteroid
            asteroid_y = jax.lax.cond(
                overlap_x,
                lambda: jax.random.randint(subkey_y, [], self.consts.MIN_ENTITY_Y, self.consts.MAX_ENTITY_Y-sz_overlap+1),
                lambda: jax.random.randint(subkey_y, [], self.consts.MIN_ENTITY_Y, self.consts.MAX_ENTITY_Y+1)
            )
            # compute whether the new asteroid overlaps with a safe zone around the player on the y-axis
            overlap_y = (jnp.maximum(self.to_screen_pos(player_y) - self.consts.SAFE_ZONE[1], asteroid_y)
                         < jnp.minimum(self.to_screen_pos(player_y) + self.consts.PLAYER_SIZE[1] + self.consts.SAFE_ZONE[1], asteroid_y + self.consts.ASTEROID_SIZE_L[1]))

            #compute final y-coordinate such that the new asteroid does not overlap with a safe zone around the player
            asteroid_y = jax.lax.cond(
                jnp.logical_and(overlap_x, overlap_y),
                lambda: asteroid_y+sz_overlap,
                lambda: asteroid_y
            )

            # set new asteroid
            return (asteroid_states_and_key[0].at[i].set(jnp.array([
                asteroid_x,
                asteroid_y,
                jax.random.randint(subkey_rot, [], 0, 4),
                jax.random.randint(subkey_shape, [], 1, 3),
                jax.random.randint(subkey_color, [], 0, 8)])),
                key)

        return jax.lax.fori_loop(0, self.consts.NEW_ASTEROIDS_COUNT, get_new_asteroid_state, (jnp.zeros((self.consts.MAX_NUMBER_OF_ASTEROIDS, 5)).astype(jnp.int32), rng_key))

    @partial(jax.jit, static_argnums=(0,))
    def player_safe(self, player_x, player_y, asteroid_states):
        """
        Returns True if no asteroid is within the safe zone around the player
        """
        def get_index_safe(i, safe):
            asteroid_dims = jax.lax.switch(
                asteroid_states[i][3],
                [
                    lambda: (0, 0),
                    lambda: self.consts.ASTEROID_SIZE_L,
                    lambda: self.consts.ASTEROID_SIZE_L,
                    lambda: self.consts.ASTEROID_SIZE_M,
                    lambda: self.consts.ASTEROID_SIZE_S
                ]
            )
            # returns True if player is safe from asteroid i and was safe previously
            return jnp.logical_and(safe,
                jnp.logical_not(
                    self.entities_collide(
                        self.to_screen_pos(player_x) - self.consts.SAFE_ZONE[0],
                        self.to_screen_pos(player_y) - self.consts.SAFE_ZONE[1],
                        self.consts.PLAYER_SIZE[0] + 2*self.consts.SAFE_ZONE[0],
                        self.consts.PLAYER_SIZE[1] + 2*self.consts.SAFE_ZONE[1],
                        asteroid_states[i][0], asteroid_states[i][1], asteroid_dims[0], asteroid_dims[1])))

        return jax.lax.fori_loop(
            0,
            self.consts.MAX_NUMBER_OF_ASTEROIDS,
            get_index_safe,
            True
        )


    def reset(self, key: jax.random.PRNGKey = jax.random.PRNGKey(1234)) -> Tuple[AsteroidsObservation, AsteroidsState]:
        """
        Resets the game state to the initial state.
        Returns the initial state and respective observation.
        """
        state = AsteroidsState(
            player_x=jnp.array(self.consts.INITIAL_PLAYER_X).astype(jnp.int32),
            player_y=jnp.array(self.consts.INITIAL_PLAYER_Y).astype(jnp.int32),
            player_speed_x=jnp.array(0).astype(jnp.int32),
            player_speed_y=jnp.array(0).astype(jnp.int32),
            player_rotation=jnp.array(self.consts.INITIAL_PLAYER_ROTATION).astype(jnp.int32),

            missile_states=jnp.zeros((2, 6)).astype(jnp.int32),
            asteroid_states=jnp.array(self.consts.INITIAL_ASTEROID_STATES).astype(jnp.int32),

            missile_rdy=jnp.array(True).astype(jnp.bool),
            colliding_asteroids=jnp.zeros((3, 3)).astype(jnp.int32),

            score=jnp.array(0).astype(jnp.int32),
            lives=jnp.array(self.consts.STARTING_LIVES).astype(jnp.int32),
            respawn_timer=jnp.array(0).astype(jnp.int32),

            side_step_counter=jnp.array(115).astype(jnp.int32),
            step_counter=jnp.array(0).astype(jnp.int32),
            rng_key = key
        )
        initial_obs = self._get_observation(state)

        return initial_obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self, state: AsteroidsState, action: chex.Array
    ) -> Tuple[AsteroidsObservation, AsteroidsState, float, bool, AsteroidsInfo]:
        # Translate compact agent action index to ALE console action
        action = jnp.take(self.ACTION_SET, action.astype(jnp.int32))

        # update player position, speed and rotation
        player_x, player_y, player_speed_x, player_speed_y, player_rotation, respawn_timer, rng_key = self.player_step(
            state.player_x, state.player_y, state.player_speed_x, state.player_speed_y,
            state.player_rotation, action, state.respawn_timer, state.rng_key
        )
        # player rotation is updated in every fourth step only
        player_rotation = jax.lax.cond(
            (state.step_counter % 4 == 1),
            lambda: player_rotation,
            lambda: state.player_rotation
        )

        # update missile positions, rotations and lifespans
        missile_states, missile_rdy = self.missile_step(
            state, player_x, player_y, player_speed_x, player_speed_y, player_rotation, action, respawn_timer <= 0
        )

        # update asteroids
        asteroid_states, side_step_counter, rng_key = self.asteroids_step(state)

        side_step = side_step_counter > state.side_step_counter
        asteroid_states, colliding_asteroids, raw_score, p_hit, m_hit, rng_key = self.resolve_collisions(
            self.to_screen_pos(player_x),
            self.to_screen_pos(player_y),
            respawn_timer <= 0,
            missile_states,
            asteroid_states,
            side_step,
            state.score,
            rng_key,
        )

        # reset score if it exceeds maximum
        score = jax.lax.cond(
            raw_score >= self.consts.MAX_SCORE,
            lambda: raw_score - self.consts.MAX_SCORE,
            lambda: raw_score
        )

        # set missiles to inactive if they hit an asteroid
        missile_states = jax.lax.cond(
            m_hit[0] >= 0,
            lambda: missile_states.at[0].set(jnp.array([0, 0, 0, 0, 0, 0])),
            lambda: missile_states
        )
        missile_states = jax.lax.cond(
            m_hit[1] >= 0,
            lambda: missile_states.at[1].set(jnp.array([0, 0, 0, 0, 0, 0])),
            lambda: missile_states
        )

        # reset player if hit
        player_x, player_y, player_speed_x, player_speed_y, player_rotation, lives = jax.lax.cond(
            respawn_timer == self.consts.RESPAWN_DELAY - 11,
            lambda: (self.consts.INITIAL_PLAYER_X, self.consts.INITIAL_PLAYER_Y, 0, 0, self.consts.INITIAL_PLAYER_ROTATION, state.lives-1),
            lambda: (player_x, player_y, player_speed_x, player_speed_y, player_rotation, state.lives)
        )

        # tick post-hyperspace re-entry cooldown back to 0 (ship is active/collidable while < 0)
        respawn_timer = jax.lax.cond(
            respawn_timer < 0,
            lambda: respawn_timer + 1,
            lambda: respawn_timer
        )
        # update respawn timer if it is not zero already, delay respawn until spawn area is clear
        respawn_timer = jax.lax.cond(
            jnp.logical_and(
                jnp.logical_and(respawn_timer > 0, respawn_timer <= self.consts.RESPAWN_DELAY),
                jnp.logical_or(
                    self.player_safe(player_x, player_y, asteroid_states),
                    jnp.logical_not(respawn_timer == 1))),
            lambda: respawn_timer-1,
            lambda: respawn_timer
        )
        respawn_timer = jax.lax.cond(
            jnp.logical_and(respawn_timer > self.consts.RESPAWN_DELAY, respawn_timer <= self.consts.RESPAWN_DELAY + self.consts.H_SPACE_DELAY),
            lambda: respawn_timer+1,
            lambda: respawn_timer
        )
        respawn_timer = jax.lax.cond(
            respawn_timer > self.consts.RESPAWN_DELAY + self.consts.H_SPACE_DELAY,
            lambda: -self.consts.H_SPACE_COOLDOWN,
            lambda: respawn_timer
        )
        # set respawn timer when player is hit
        respawn_timer = jax.lax.cond(
            p_hit >= 0,
            lambda: self.consts.RESPAWN_DELAY,
            lambda: respawn_timer
        )

        # update lives from unwrapped score so wrapping at MAX_SCORE grants the extra life
        lives = lives + raw_score//self.consts.POINTS_PER_LIFE - state.score//self.consts.POINTS_PER_LIFE
        # limit lives at maximum
        lives = jax.lax.cond(
            lives > self.consts.MAX_LIVES,
            lambda: self.consts.MAX_LIVES,
            lambda: lives
        )

        # enter new stage if there are no active asteroids left
        asteroid_states, rng_key = jax.lax.cond(
            jnp.count_nonzero(asteroid_states, 0)[3] <= 0,
            lambda: self.new_stage(player_x, player_y, rng_key),
            lambda: (asteroid_states, rng_key)
        )

        # update step counter (reset if lives are zero)
        step_counter = jax.lax.cond(
            lives <= 0,
            lambda: 0,
            lambda: state.step_counter + 1
        )

        # update game state
        new_state = AsteroidsState(
            player_x=player_x,
            player_y=player_y,
            player_speed_x=player_speed_x,
            player_speed_y=player_speed_y,
            player_rotation=player_rotation,

            missile_states=missile_states,
            asteroid_states=asteroid_states,

            missile_rdy=missile_rdy,
            colliding_asteroids=colliding_asteroids,

            lives=lives,
            score=score,
            respawn_timer=respawn_timer,

            side_step_counter=side_step_counter,
            step_counter=step_counter,
            rng_key=rng_key
        )

        done = self._get_done(new_state)
        env_reward = self._get_reward(state, new_state)
        info = self._get_info(new_state)
        observation = self._get_observation(new_state)

        return observation, new_state, env_reward, done, info

    def render(self, state: AsteroidsState) -> jnp.ndarray:
        return self.renderer.render(state)

    @partial(jax.jit, static_argnums=(0,))
    def _get_observation(self, state: AsteroidsState):
        # player
        player = ObjectObservation.create(
            x=self.to_screen_pos(state.player_x),
            y=self.to_screen_pos(state.player_y),
            width=jnp.array(self.consts.PLAYER_SIZE[0]),
            height=jnp.array(self.consts.PLAYER_SIZE[1]),
            orientation=state.player_rotation,
            active=state.respawn_timer <= 0
        )

        # missiles
        missiles = ObjectObservation.create(
            x=state.missile_states[:, 0],
            y=state.missile_states[:, 1],
            width=jnp.full_like(state.missile_states[:, 0], self.consts.MISSILE_SIZE[0]),
            height=jnp.full_like(state.missile_states[:, 1], self.consts.MISSILE_SIZE[1]),
            orientation=state.missile_states[:, 4],
            active=state.missile_states[:, 5] > 0
        )

        asteroids = ObjectObservation.create(
            x=state.asteroid_states[:, 0],
            y=state.asteroid_states[:, 1],
            width=jax.vmap(lambda size: jax.lax.switch(
                size,
                [
                    lambda: 0,
                    lambda: self.consts.ASTEROID_SIZE_L[0],
                    lambda: self.consts.ASTEROID_SIZE_L[0],
                    lambda: self.consts.ASTEROID_SIZE_M[0],
                    lambda: self.consts.ASTEROID_SIZE_S[0]
                ]
            ))(state.asteroid_states[:, 3]),
            height=jax.vmap(lambda size: jax.lax.switch(
                size,
                [
                    lambda: 0,
                    lambda: self.consts.ASTEROID_SIZE_L[1],
                    lambda: self.consts.ASTEROID_SIZE_L[1],
                    lambda: self.consts.ASTEROID_SIZE_M[1],
                    lambda: self.consts.ASTEROID_SIZE_S[1]
                ]
            ))(state.asteroid_states[:, 3]),
            orientation=state.asteroid_states[:, 2],
            active=state.asteroid_states[:, 3] != self.consts.INACTIVE
        )

        return AsteroidsObservation(
            player=player,
            missiles=missiles,
            asteroids=asteroids,
            score=state.score,
            lives=state.lives
        )

    
    def action_space(self) -> spaces.Discrete:
        return spaces.Discrete(len(self.ACTION_SET))

    def observation_space(self) -> spaces.Dict:
        """Returns the observation space for Asteroids.
        The observation contains:
        - player: ObjectObservation (x, y, width, height, active, visual_id, orientation)
        - missiles: array of shape (2, 6) with (x, y, width, height, rotation, active)
        - asteroids: array of shape (17, 6) with (x, y, width, height, rotation, active)
        - score: int (0-100000)
        - lives: int (0-9)
        """
        return spaces.Dict({
            "player": spaces.get_object_space(n=None, screen_size=(self.consts.HEIGHT, self.consts.WIDTH)),
            "missiles": spaces.get_object_space(n=2, screen_size=(self.consts.HEIGHT, self.consts.WIDTH)),
            "asteroids": spaces.get_object_space(n=self.consts.MAX_NUMBER_OF_ASTEROIDS, screen_size=(self.consts.HEIGHT, self.consts.WIDTH)),
            "score": spaces.Box(low=0, high=self.consts.MAX_SCORE, shape=(), dtype=jnp.int32),
            "lives": spaces.Box(low=0, high=self.consts.MAX_LIVES, shape=(), dtype=jnp.int32)
        })

    def image_space(self) -> spaces.Box:
        """Returns the image space for Asteroids.
        The image is a RGB image with shape (210, 160, 3).
        """
        return spaces.Box(
            low=0,
            high=255,
            shape=(210, 160, 3),
            dtype=jnp.uint8
        )

    @partial(jax.jit, static_argnums=(0,))
    def _get_info(self, state: AsteroidsState) -> AsteroidsInfo:
        return AsteroidsInfo(score=state.score, step_counter=state.step_counter)

    @partial(jax.jit, static_argnums=(0,))
    def _get_reward(self, previous_state: AsteroidsState, state: AsteroidsState):
        diff = state.score - previous_state.score
        return jnp.where(
            diff < -(self.consts.MAX_SCORE // 2),
            diff + self.consts.MAX_SCORE,
            diff,
        )

    @partial(jax.jit, static_argnums=(0,))
    def _get_done(self, state: AsteroidsState) -> bool:
        return state.lives <= 0

class AsteroidsRenderer(JAXGameRenderer):
    """JAX-based Asteroids game renderer, optimized with the declarative asset pipeline."""

    def __init__(self, consts: AsteroidsConstants = None, config: render_utils.RendererConfig = None):
        """Initializes the renderer by loading and processing all assets."""
        self.consts = consts or AsteroidsConstants()
        super().__init__(self.consts)
        
        # Use injected config if provided, else default
        if config is None:
            self.config = render_utils.RendererConfig(
                game_dimensions=(self.consts.HEIGHT, self.consts.WIDTH),
                channels=3,
                downscale=None
            )
        else:
            self.config = config
        self.jr = render_utils.JaxRenderingUtils(self.config)

        # 1. Start from (possibly modded) asset config provided via constants
        final_asset_config = list(self.consts.ASSET_CONFIG)
        
        sprite_path = os.path.join(render_utils.get_base_sprite_dir(), "asteroids")
        
        # 2. Load all assets, create palette, and generate ID masks
        (
            self.PALETTE,
            self.SHAPE_MASKS,
            self.BACKGROUND,
            self.COLOR_TO_ID,
            self.FLIP_OFFSETS,
        ) = self.jr.load_and_setup_assets(final_asset_config, sprite_path)

        # Pre-stack all related sprites for easy indexing in the render loop
        self.PLAYER_MASKS_STACKED = self._stack_player_masks()
        self.ASTEROID_MASKS_STACKED = self._stack_asteroid_masks()
        self.ASTEROID_DEATH_MASKS_STACKED = self._stack_asteroid_death_masks()

        self.ASTEROID_SIZE_OFFSET_MAP = jnp.array([0, 8, 16, 24])
        self.DEATH_SIZE_OFFSET_MAP = jnp.array([0, 0, 2, 4])

    def _stack_player_masks(self) -> jnp.ndarray:
        """Helper to get all player-related masks from the main padded group."""
        # The first 16 are rotation, the next 3 are death animations
        return self.SHAPE_MASKS['player_group']

    def _stack_asteroid_masks(self) -> jnp.ndarray:
        """Helper to get the standard asteroid masks from the main padded group."""
        # The first 32 masks are the standard asteroids
        return self.SHAPE_MASKS['asteroid_group'][:32]

    def _stack_asteroid_death_masks(self) -> jnp.ndarray:
        """Helper to get the asteroid death animation masks from the main padded group."""
        # The last 6 masks are the death animations
        return self.SHAPE_MASKS['asteroid_group'][32:]

    @partial(jax.jit, static_argnums=(0,))
    def render(self, state: AsteroidsState) -> chex.Array:
        raster = self.jr.create_object_raster(self.BACKGROUND)

        # player and missile rendering (both clipped)
        player_mask = self.PLAYER_MASKS_STACKED[state.player_rotation]
        player_mask = jax.lax.cond(
            (state.respawn_timer == 134) | (state.respawn_timer == 135),
            lambda: self.PLAYER_MASKS_STACKED[16], lambda: player_mask)
        player_mask = jax.lax.cond(
            (state.respawn_timer >= 130) & (state.respawn_timer < 134),
            lambda: self.PLAYER_MASKS_STACKED[17], lambda: player_mask)
        player_mask = jax.lax.cond(
            (state.respawn_timer >= 126) & (state.respawn_timer < 130),
            lambda: self.PLAYER_MASKS_STACKED[18], lambda: player_mask)
        is_visible = (state.step_counter % 2 == 0) & \
                     ((state.respawn_timer >= 126) & (state.respawn_timer < 136) | (state.respawn_timer <= 0))
        raster = jax.lax.cond(
            is_visible,
            lambda r: self.jr.render_at_clipped(
                r, (state.player_x // 256) * 2, (state.player_y // 256) * 2, player_mask),
            lambda r: r,
            raster
        )
        raster = jax.lax.cond(
            (state.step_counter % 2 == 0) & (state.missile_states[0][5] > 0),
            lambda r: self.jr.render_at_clipped(r, state.missile_states[0][0], state.missile_states[0][1], self.SHAPE_MASKS['missile1']),
            lambda r: r, raster
        )
        raster = jax.lax.cond(
            (state.step_counter % 2 == 0) & (state.missile_states[1][5] > 0),
            lambda r: self.jr.render_at_clipped(r, state.missile_states[1][0], state.missile_states[1][1], self.SHAPE_MASKS['missile2']),
            lambda r: r, raster
        )

        # --- Render Asteroids ---
        asteroid_x = state.asteroid_states[:, 0]
        asteroid_y = state.asteroid_states[:, 1]
        asteroid_sizes = state.asteroid_states[:, 3]
        asteroid_colors = state.asteroid_states[:, 4]

        safe_sizes = jnp.maximum(asteroid_sizes - 1, 0)
        size_offsets = self.ASTEROID_SIZE_OFFSET_MAP[safe_sizes]
        asteroid_indices = size_offsets + asteroid_colors

        asteroid_ids = jnp.arange(self.consts.MAX_NUMBER_OF_ASTEROIDS)
        is_colliding = jax.vmap(
            lambda asteroid_id: jnp.any(asteroid_id == state.colliding_asteroids[:, 0])
        )(asteroid_ids)
        is_active = (state.step_counter % 2 == 1) & (asteroid_sizes != self.consts.INACTIVE) & ~is_colliding

        def render_asteroid(i, r):
            return jax.lax.cond(
                is_active[i],
                lambda ras: self.jr.render_at_clipped(
                    ras, asteroid_x[i], asteroid_y[i], self.ASTEROID_MASKS_STACKED[asteroid_indices[i]]
                ),
                lambda ras: ras,
                r,
            )

        raster = jax.lax.fori_loop(0, self.consts.MAX_NUMBER_OF_ASTEROIDS, render_asteroid, raster)

        # --- Render Asteroid Death Animations ---
        def render_asteroid_death_animation(i, r):
            colliding_asteroid = state.colliding_asteroids[i]
            original_asteroid_idx = colliding_asteroid[0]
            
            # get the current death animation step
            size_offset = self.DEATH_SIZE_OFFSET_MAP[colliding_asteroid[1] - 1]
            death_idx = size_offset + colliding_asteroid[2]
            mask = self.ASTEROID_DEATH_MASKS_STACKED[death_idx]
            
            is_active = (state.step_counter % 2 == 1) & (original_asteroid_idx != -1)
            
            def _draw(ras):
                original_asteroid = state.asteroid_states[original_asteroid_idx]
                return self.jr.render_at(ras, original_asteroid[0], original_asteroid[1], mask)

            return jax.lax.cond(is_active, _draw, lambda ras: ras, r)
        raster = jax.lax.fori_loop(0, 3, render_asteroid_death_animation, raster)

        # wall and UI rendering.
        wall_color_id = self.COLOR_TO_ID[self.consts.WALL_COLOR]
        wall_positions = jnp.array([[0, 0], [0, self.consts.HEIGHT - self.consts.WALL_BOTTOM_HEIGHT]])
        wall_sizes = jnp.array([[self.consts.WIDTH, self.consts.WALL_TOP_HEIGHT], [self.consts.WIDTH, self.consts.WALL_BOTTOM_HEIGHT]])
        raster = self.jr.draw_rects(raster, wall_positions, wall_sizes, wall_color_id)
        def _get_number_of_digits(val):
            return jax.lax.cond(val < 10, lambda: 1, lambda: 
                   jax.lax.cond(val < 100, lambda: 2, lambda: 
                   jax.lax.cond(val < 1000, lambda: 3, lambda: 
                   jax.lax.cond(val < 10000, lambda: 4, lambda: 5))))    
        score_digits_arr = self.jr.int_to_digits(state.score, max_digits=5)
        num_score_digits = _get_number_of_digits(state.score)
        raster = self.jr.render_label_selective(raster, 68 - 16 * (num_score_digits - 1), 5,
                                                score_digits_arr, self.SHAPE_MASKS['digits'], 
                                                5 - num_score_digits, num_score_digits, spacing=16, max_digits_to_render=5)
        lives_digits_arr = self.jr.int_to_digits(state.lives, max_digits=1)
        raster = self.jr.render_label(raster, 132, 5, lives_digits_arr, self.SHAPE_MASKS['digits'], spacing=16, max_digits=1)

        return self.jr.render_from_palette(raster, self.PALETTE)