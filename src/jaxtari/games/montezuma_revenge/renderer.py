import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
import os
import sys

from jaxtari.renderers import JAXGameRenderer
from jaxtari.rendering import jax_rendering_utils as render_utils
from jaxtari.games.montezuma_revenge.core import MontezumaRevengeConstants, MontezumaRevengeState, enemy_bounce_offsets, rope_widths
from jaxtari.games.montezuma_revenge.rooms import load_room
from jaxtari.games.mods.montezuma_revenge.custom_rooms import load_custom_room

class MontezumaRevengeRenderer(JAXGameRenderer):
    def __init__(self, consts: MontezumaRevengeConstants = None, config: render_utils.RendererConfig = None):
        super().__init__(consts)
        self.consts = consts or MontezumaRevengeConstants()
        
        if config is None:
            self.config = render_utils.RendererConfig(
                game_dimensions=(self.consts.HEIGHT, self.consts.WIDTH),
                channels=3,
                downscale=None
            )
        else:
            self.config = config

        self.pre_load_rooms = self.consts.RENDERER_PRELOAD_ROOMS

        self.jr = render_utils.JaxRenderingUtils(self.config)
        sprite_path = os.path.join(render_utils.get_base_sprite_dir(), "montezuma")
        
        # Transparent background base for the 210x160 raster
        bg_data = jnp.zeros((self.consts.HEIGHT, self.consts.WIDTH, 4), dtype=jnp.uint8)
        bg_data = bg_data.at[:, :, 3].set(jnp.uint8(255)) # Opaque black
        
        final_asset_config = [
            {'name': 'bg', 'type': 'background', 'data': bg_data},
            {'name': 'room_bg_0', 'type': 'single', 'file': 'backgrounds/base_sprite_level_0.npy', 'transpose': False},
            {'name': 'room_bg_1', 'type': 'single', 'file': 'backgrounds/mid_room_level_0.npy', 'transpose': False},
            {'name': 'room_bg_2', 'type': 'single', 'file': 'backgrounds/base_sprite_level_1.npy', 'transpose': False},
            {'name': 'room_bg_3', 'type': 'single', 'file': 'backgrounds/mid_room_level_1.npy', 'transpose': False},
            {'name': 'room_bg_4', 'type': 'single', 'file': 'backgrounds/base_sprite_level_3.npy', 'transpose': False},
            {'name': 'room_bg_level2_base', 'type': 'single', 'file': 'backgrounds/base_sprite_level_2.npy', 'transpose': False},
            {'name': 'room_bg_level2_room0', 'type': 'single', 'file': 'backgrounds/room_0_level_2.npy', 'transpose': False},
            {'name': 'room_bg_level2_room6', 'type': 'single', 'file': 'backgrounds/room_6_level_2.npy', 'transpose': False},
            {'name': 'room_bg_level2_pit', 'type': 'single', 'file': 'backgrounds/pitroom_level_2.npy', 'transpose': False},
            {'name': 'room_bg_pit_original', 'type': 'single', 'file': 'backgrounds/pitroom.npy', 'transpose': False},
            {'name': 'room_bg_bonus', 'type': 'single', 'file': 'backgrounds/bonus_room_sprite.npy', 'transpose': False},
            {
                'name': 'player', 'type': 'group',
                'files': [
                    'player/player_sprite.npy',
                    'player/walking_0.npy',
                    'player/walking_1.npy',
                    'player/ladder_climb1.npy',
                    'player/ladder_climb2.npy',
                    'player/rope_climb_0.npy',
                    'player/rope_climb_1.npy',
                    'player/player_jump.npy',
                    'player/player_splosh_0.npy',
                    'player/player_splosh_1.npy',
                    'player/splutter_0.npy',
                    'player/splutter_1.npy'
                ]
            },
            {
                'name': 'skull', 'type': 'group',
                'files': [f'enemies/skull_cycle/skull_{i}.npy' for i in range(1, 17)]
            },
            {
                'name': 'spider', 'type': 'single', 'file': 'enemies/spidder.npy', 'transpose': False
            },
            {
                'name': 'snake', 'type': 'group',
                'files': ['enemies/snake_0.npy', 'enemies/snake_1.npy']
            },
            {'name': 'key', 'type': 'single', 'file': 'items/key.npy', 'transpose': False},
            {'name': 'gem', 'type': 'single', 'file': 'items/gem.npy', 'transpose': False},
            {'name': 'amulet', 'type': 'single', 'file': 'items/amulet.npy', 'transpose': False},
            {'name': 'sword', 'type': 'single', 'file': 'items/sword.npy', 'transpose': False},
            {
                'name': 'torch', 'type': 'group',
                'files': ['items/torch_1.npy', 'items/torch_2.npy']
            },
            {'name': 'door', 'type': 'single', 'file': 'door.npy', 'transpose': False},
            {'name': 'conveyor', 'type': 'single', 'file': 'conveyor_belt.npy', 'transpose': False},
            {
                'name': 'dropout_floor',
                'type': 'group',
                'files': ['other_dropout_floor.npy', 'other_dropout_floor2.npy']
            },
            {
                'name': 'pitroom_dropout_floor',
                'type': 'group',
                'files': ['pitroom_dropout_floor.npy', 'pitroom_dropout_floor2.npy']
            },
            {'name': 'life', 'type': 'single', 'file': 'life_sprite.npy', 'transpose': False},
            {'name': 'digit_0', 'type': 'single', 'file': 'digits/digit_0.npy', 'transpose': False},
            {'name': 'digit_1', 'type': 'single', 'file': 'digits/digit_1.npy', 'transpose': False},
            {'name': 'digit_2', 'type': 'single', 'file': 'digits/digit_2.npy', 'transpose': False},
            {'name': 'digit_3', 'type': 'single', 'file': 'digits/digit_3.npy', 'transpose': False},
            {'name': 'digit_4', 'type': 'single', 'file': 'digits/digit_4.npy', 'transpose': False},
            {'name': 'digit_5', 'type': 'single', 'file': 'digits/digit_5.npy', 'transpose': False},
            {'name': 'digit_6', 'type': 'single', 'file': 'digits/digit_6.npy', 'transpose': False},
            {'name': 'digit_7', 'type': 'single', 'file': 'digits/digit_7.npy', 'transpose': False},
            {'name': 'digit_8', 'type': 'single', 'file': 'digits/digit_8.npy', 'transpose': False},
            {'name': 'digit_9', 'type': 'single', 'file': 'digits/digit_9.npy', 'transpose': False},
            {'name': 'digit_none', 'type': 'single', 'file': 'digits/digit_none.npy', 'transpose': False},
        ]
        
        (
            self.PALETTE,
            self.SHAPE_MASKS,
            self.BACKGROUND,
            self.COLOR_TO_ID,
            self.FLIP_OFFSETS
        ) = self.jr.load_and_setup_assets(final_asset_config, sprite_path)

        # ROM D02A walking bitmap is one row above the retained asset.
        walk = self.SHAPE_MASKS["player"][2]
        self.ORIGINAL_WALK_1 = walk
        corrected_walk = jnp.concatenate((walk[1:], jnp.full_like(walk[:1], self.jr.TRANSPARENT_ID)))
        self.SHAPE_MASKS["player"] = self.SHAPE_MASKS["player"].at[2].set(corrected_walk)

        # Accurate ladder color for Difficulty 1, Layer 1
        self.LADDER_COLOR = jnp.array([66, 158, 130], dtype=jnp.uint8)
        self.PALETTE, self.LADDER_ID = self.jr.add_palette_color(self.PALETTE, self.LADDER_COLOR)

        # Accurate ladder color for Difficulty 1, Layer 2 (purple)
        self.LADDER_COLOR_L2 = jnp.array([104, 25, 154], dtype=jnp.uint8)
        self.PALETTE, self.LADDER_ID_L2 = self.jr.add_palette_color(self.PALETTE, self.LADDER_COLOR_L2)
        
        # Blue ladder color for long ladders
        self.BLUE_LADDER_COLOR = jnp.array([24, 59, 157], dtype=jnp.uint8)
        self.PALETTE, self.BLUE_LADDER_ID = self.jr.add_palette_color(self.PALETTE, self.BLUE_LADDER_COLOR)

        # Yellow ladder color for long ladders
        self.YELLOW_LADDER_COLOR = jnp.array([204, 216, 110], dtype=jnp.uint8)
        self.PALETTE, self.YELLOW_LADDER_ID = self.jr.add_palette_color(self.PALETTE, self.YELLOW_LADDER_COLOR)

        # Accurate door color
        self.DOOR_COLOR = jnp.array([232, 204, 99], dtype=jnp.uint8)
        self.PALETTE, self.DOOR_ID = self.jr.add_palette_color(self.PALETTE, self.DOOR_COLOR)
        
        # Laser color
        self.LASER_COLOR = jnp.array([101, 111, 228], dtype=jnp.uint8)
        self.PALETTE, self.LASER_ID = self.jr.add_palette_color(self.PALETTE, self.LASER_COLOR)
        
        # Level 2 platform blue color
        self.LEVEL2_PLATFORM_COLOR = jnp.array([45, 87, 176], dtype=jnp.uint8)
        self.PALETTE, self.LEVEL2_PLATFORM_ID = self.jr.add_palette_color(self.PALETTE, self.LEVEL2_PLATFORM_COLOR)

        # Room 31 (ROOM_3_7) specific colors
        self.ORANGE_LADDER_COLOR = jnp.array([213, 130, 74], dtype=jnp.uint8)
        self.PALETTE, self.ORANGE_LADDER_ID = self.jr.add_palette_color(self.PALETTE, self.ORANGE_LADDER_COLOR)

        self.DEEP_BLUE_PLATFORM_COLOR = jnp.array([24, 26, 167], dtype=jnp.uint8)
        self.PALETTE, self.DEEP_BLUE_PLATFORM_ID = self.jr.add_palette_color(self.PALETTE, self.DEEP_BLUE_PLATFORM_COLOR)

        # Gray color for neutralized enemies
        self.GRAY_COLOR = jnp.array([142, 142, 142], dtype=jnp.uint8)
        self.PALETTE, self.GRAY_ID = self.jr.add_palette_color(self.PALETTE, self.GRAY_COLOR)

        # Sarlacc pit colors for ROOM_2_3
        self.PIT_RGB_BASE = jnp.array([210, 164, 74], dtype=jnp.uint8)
        self.PIT_PATTERN = jnp.array([
            [2, 1, 0, 1, 2, 1, 0, 1, 2],
            [1, 0, 1, 2, 1, 0, 1, 2, 3],
            [0, 1, 2, 1, 0, 1, 2, 3, 2],
            [1, 2, 1, 0, 1, 2, 3, 2, 1]
        ], dtype=jnp.int32)
        
        self.PIT_COLORS = []
        for i in range(8):
            color_index = i
            r = int(-(0.65*color_index**2)-(14*color_index)+210)
            r = max(r, 0)
            g = int(-(color_index**2)-(19*color_index)+164)
            g = max(g, 0)
            b = int(-(0.88*color_index**2)-(11.25*color_index)+74)
            b = max(b, 0)
            self.PIT_COLORS.append([r, g, b])
        
        self.PALETTE, self.PIT_COLOR_IDS = self.jr.add_palette_colors(self.PALETTE, self.PIT_COLORS)
        
        door_mask = self.SHAPE_MASKS["door"]
        self.SHAPE_MASKS["door"] = jnp.where(door_mask != self.jr.TRANSPARENT_ID, self.DOOR_ID, self.jr.TRANSPARENT_ID)

        self.digit_masks = jnp.stack([
            self.SHAPE_MASKS["digit_none"],
            self.SHAPE_MASKS["digit_0"],
            self.SHAPE_MASKS["digit_1"],
            self.SHAPE_MASKS["digit_2"],
            self.SHAPE_MASKS["digit_3"],
            self.SHAPE_MASKS["digit_4"],
            self.SHAPE_MASKS["digit_5"],
            self.SHAPE_MASKS["digit_6"],
            self.SHAPE_MASKS["digit_7"],
            self.SHAPE_MASKS["digit_8"],
            self.SHAPE_MASKS["digit_9"],
        ])
        self.temple_color_maps = self._create_temple_color_maps()

        # Walls, stamped room sprites and holes depend on room_id alone: build
        # them once per room. Ladders and ropes are still drawn from the state.
        # The extra last entry is the default geometry, used for any room_id
        # outside [0, MAX_ROOMS) exactly as the per-room conditions would be.
        self.static_room_backgrounds = jax.jit(jax.vmap(self._build_static_room_background))(
            jnp.arange(self.consts.MAX_ROOMS + 1, dtype=jnp.int32))
        self._hud_strip_h = self._compute_hud_strip_height()
        # Area blanked in dark rooms without a torch.
        self._room_area_mask = self.jr.draw_rects(
            jnp.zeros_like(self.BACKGROUND), jnp.array([[0, 47]]), jnp.array([[160, 149]]), jnp.uint8(1)) == 1

        if self.pre_load_rooms:
            room_template_state = self._create_room_geometry_template_state()
            self.room_backgrounds = jnp.stack([
                self._build_room_background(room_id, self._load_room_geometry(room_id, room_template_state))
                for room_id in range(self.consts.MAX_ROOMS)
            ])

    def _create_temple_color_maps(self):
        """Map room-geometry colors by temple and floor, before drawing sprites.

        ALE's NTSC palette advances the two playfield colors one pair per temple.
        Assets contain the first temple's colors. Keep that temple, custom
        rooms, the bonus room, and non-playfield colors unchanged.
        """
        color_pairs = (
            ((66, 158, 130), (24, 59, 157)),
            ((104, 25, 154), (204, 216, 110)),
            ((45, 87, 176), (92, 186, 92)),
            ((24, 26, 167), (213, 130, 74)),
            ((72, 160, 72), (24, 26, 167)),
            ((51, 26, 163), (223, 183, 85)),
        )
        self.PALETTE, pair_ids = self.jr.add_palette_colors(
            self.PALETTE, [color for pair in color_pairs for color in pair])
        pair_ids = pair_ids.reshape(6, 2).tolist()
        # Drawing helpers append their own IDs for some asset colors.
        aliases = {
            (66, 158, 130): [self.LADDER_ID],
            (24, 59, 157): [self.BLUE_LADDER_ID],
            (104, 25, 154): [self.LADDER_ID_L2],
            (204, 216, 110): [self.YELLOW_LADDER_ID],
            (45, 87, 176): [self.LEVEL2_PLATFORM_ID],
            (24, 26, 167): [self.DEEP_BLUE_PLATFORM_ID],
            (213, 130, 74): [self.ORANGE_LADDER_ID],
        }
        floors = ((3, 4, 5), (10, 11, 12, 13, 14),
                  (17, 18, 19, 20, 21, 22, 23), (25, 26, 27, 28, 29, 30, 31, 32))
        identity = list(range(self.PALETTE.shape[0]))
        maps = [[identity.copy() for _ in range(self.consts.MAX_ROOMS)] for _ in range(3)]
        for temple in (1, 2):
            for floor, rooms in enumerate(floors):
                for room in rooms:
                    roles = {color_pairs[floor][0]: 0, color_pairs[floor][1]: 1}
                    # Some shared geometry helpers use IDs from another floor.
                    if floor:
                        roles[(66, 158, 130)] = 1 if room == 23 else 0
                    if floor >= 2:
                        roles[(45, 87, 176)] = 0
                        roles[(104, 25, 154)] = 0
                        roles[(24, 26, 167)] = 0
                    for color, role in roles.items():
                        source_ids = aliases.get(color, [])
                        asset_id = self.COLOR_TO_ID.get(color)
                        if asset_id is not None:
                            source_ids = [asset_id, *source_ids]
                        for source_id in source_ids:
                            maps[temple][room][int(source_id)] = pair_ids[floor + temple][role]
        return jnp.asarray(maps, dtype=self.BACKGROUND.dtype)

    def _create_room_geometry_template_state(self) -> MontezumaRevengeState:
        return MontezumaRevengeState(
            room_id=jnp.array(self.consts.INITIAL_ROOM_ID, dtype=jnp.int32),
            lives=jnp.array(5, dtype=jnp.int32),
            score=jnp.array([0], dtype=jnp.int32),
            frame_count=jnp.array(0, dtype=jnp.int32),
            player_x=jnp.array(self.consts.INITIAL_PLAYER_X, dtype=jnp.int32),
            player_y=jnp.array(self.consts.INITIAL_PLAYER_Y, dtype=jnp.int32),
            player_vx=jnp.array(0, dtype=jnp.int32),
            player_vy=jnp.array(0, dtype=jnp.int32),
            player_dir=jnp.array(1, dtype=jnp.int32),
            entry_x=jnp.array(self.consts.INITIAL_PLAYER_X, dtype=jnp.int32),
            entry_y=jnp.array(self.consts.INITIAL_PLAYER_Y, dtype=jnp.int32),
            entry_is_climbing=jnp.array(0, dtype=jnp.int32),
            entry_last_ladder=jnp.array(-1, dtype=jnp.int32),
            is_jumping=jnp.array(0, dtype=jnp.int32),
            is_falling=jnp.array(0, dtype=jnp.int32),
            fall_after_jump=jnp.array(0, dtype=jnp.int32),
            fall_distance=jnp.array(0, dtype=jnp.int32),
            jump_counter=jnp.array(0, dtype=jnp.int32),
            is_climbing=jnp.array(0, dtype=jnp.int32),
            out_of_ladder_delay=jnp.array(0, dtype=jnp.int32),
            last_rope=jnp.array(-1, dtype=jnp.int32),
            last_ladder=jnp.array(-1, dtype=jnp.int32),
            enemies_x=jnp.zeros(self.consts.MAX_ENEMIES_PER_ROOM, dtype=jnp.int32),
            enemies_y=jnp.zeros(self.consts.MAX_ENEMIES_PER_ROOM, dtype=jnp.int32),
            enemies_active=jnp.zeros(self.consts.MAX_ENEMIES_PER_ROOM, dtype=jnp.int32),
            enemies_direction=jnp.zeros(self.consts.MAX_ENEMIES_PER_ROOM, dtype=jnp.int32),
            enemies_type=jnp.zeros(self.consts.MAX_ENEMIES_PER_ROOM, dtype=jnp.int32),
            enemies_min_x=jnp.zeros(self.consts.MAX_ENEMIES_PER_ROOM, dtype=jnp.int32),
            enemies_max_x=jnp.zeros(self.consts.MAX_ENEMIES_PER_ROOM, dtype=jnp.int32),
            enemies_bouncing=jnp.zeros(self.consts.MAX_ENEMIES_PER_ROOM, dtype=jnp.int32),
            ladders_x=jnp.zeros(self.consts.MAX_LADDERS_PER_ROOM, dtype=jnp.int32),
            ladders_top=jnp.zeros(self.consts.MAX_LADDERS_PER_ROOM, dtype=jnp.int32),
            ladders_bottom=jnp.zeros(self.consts.MAX_LADDERS_PER_ROOM, dtype=jnp.int32),
            ladders_active=jnp.zeros(self.consts.MAX_LADDERS_PER_ROOM, dtype=jnp.int32),
            ropes_x=jnp.zeros(self.consts.MAX_ROPES_PER_ROOM, dtype=jnp.int32),
            ropes_top=jnp.zeros(self.consts.MAX_ROPES_PER_ROOM, dtype=jnp.int32),
            ropes_bottom=jnp.zeros(self.consts.MAX_ROPES_PER_ROOM, dtype=jnp.int32),
            ropes_active=jnp.zeros(self.consts.MAX_ROPES_PER_ROOM, dtype=jnp.int32),
            items_x=jnp.zeros(self.consts.MAX_ITEMS_PER_ROOM, dtype=jnp.int32),
            items_y=jnp.zeros(self.consts.MAX_ITEMS_PER_ROOM, dtype=jnp.int32),
            items_active=jnp.zeros(self.consts.MAX_ITEMS_PER_ROOM, dtype=jnp.int32),
            items_type=jnp.zeros(self.consts.MAX_ITEMS_PER_ROOM, dtype=jnp.int32),
            doors_x=jnp.zeros(self.consts.MAX_DOORS_PER_ROOM, dtype=jnp.int32),
            doors_y=jnp.zeros(self.consts.MAX_DOORS_PER_ROOM, dtype=jnp.int32),
            doors_active=jnp.zeros(self.consts.MAX_DOORS_PER_ROOM, dtype=jnp.int32),
            conveyors_x=jnp.zeros(self.consts.MAX_CONVEYORS_PER_ROOM, dtype=jnp.int32),
            conveyors_y=jnp.zeros(self.consts.MAX_CONVEYORS_PER_ROOM, dtype=jnp.int32),
            conveyors_active=jnp.zeros(self.consts.MAX_CONVEYORS_PER_ROOM, dtype=jnp.int32),
            conveyors_direction=jnp.zeros(self.consts.MAX_CONVEYORS_PER_ROOM, dtype=jnp.int32),
            lasers_x=jnp.zeros(self.consts.MAX_LASERS_PER_ROOM, dtype=jnp.int32),
            lasers_active=jnp.zeros(self.consts.MAX_LASERS_PER_ROOM, dtype=jnp.int32),
            laser_cycle=jnp.array(0, dtype=jnp.int32),
            platforms_x=jnp.zeros(self.consts.MAX_PLATFORMS_PER_ROOM, dtype=jnp.int32),
            platforms_y=jnp.zeros(self.consts.MAX_PLATFORMS_PER_ROOM, dtype=jnp.int32),
            platforms_width=jnp.full(self.consts.MAX_PLATFORMS_PER_ROOM, 12, dtype=jnp.int32),
            platforms_active=jnp.zeros(self.consts.MAX_PLATFORMS_PER_ROOM, dtype=jnp.int32),
            platform_cycle=jnp.array(0, dtype=jnp.int32),
            death_timer=jnp.array(0, dtype=jnp.int32),
            death_type=jnp.array(0, dtype=jnp.int32),
            inventory=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
            amulet_time=jnp.array(0, dtype=jnp.int32),
            bonus_room_timer=jnp.array(0, dtype=jnp.int32),
            first_gem_pickup=jnp.array(0, dtype=jnp.int32),
            global_enemies_active=jnp.zeros((self.consts.MAX_ROOMS, self.consts.MAX_ENEMIES_PER_ROOM), dtype=jnp.int32),
            global_enemies_type=jnp.zeros((self.consts.MAX_ROOMS, self.consts.MAX_ENEMIES_PER_ROOM), dtype=jnp.int32),
            global_items_active=jnp.zeros((self.consts.MAX_ROOMS, self.consts.MAX_ITEMS_PER_ROOM), dtype=jnp.int32),
            global_items_type=jnp.zeros((self.consts.MAX_ROOMS, self.consts.MAX_ITEMS_PER_ROOM), dtype=jnp.int32),
            global_doors_active=jnp.zeros((self.consts.MAX_ROOMS, self.consts.MAX_DOORS_PER_ROOM), dtype=jnp.int32),
            key=jax.random.PRNGKey(0),
        )

    def _load_room_geometry(self, room_id: int, template_state: MontezumaRevengeState) -> MontezumaRevengeState:
        if self.consts.CUSTOM_ROOMS:
            return load_custom_room(jnp.array(room_id, dtype=jnp.int32), template_state, self.consts)
        return load_room(jnp.array(room_id, dtype=jnp.int32), template_state, self.consts)
    
    def _build_static_room_background(self, room_id) -> jnp.ndarray:
        """Room geometry that depends on room_id alone (walls, stamps, holes)."""
        raster = self.jr.create_object_raster(self.BACKGROUND)

        room_y = 47
        room_h = 149
        room_w = 160

        def clear_room(r_in):
            pos = jnp.array([[0, room_y]])
            size = jnp.array([[room_w, room_h]])
            return self.jr.draw_rects(r_in, pos, size, jnp.uint8(0))

        def clear_hole(r_in, y0, y1, x0, x1):
            pos = jnp.array([[x0, room_y + y0]])
            size = jnp.array([[x1 - x0, y1 - y0]])
            return self.jr.draw_rects(r_in, pos, size, jnp.uint8(0))

        def stamp_room(r_in, mask):
            rr = clear_room(r_in)
            return self.jr.render_at(rr, 0, room_y, mask)

        def draw_wall(r_in, x, y0, y1, color):
            pos = jnp.array([[x, room_y + y0]])
            size = jnp.array([[4, y1 - y0]])
            return self.jr.draw_rects(
                r_in, pos, size, jnp.asarray(color, dtype=r_in.dtype)
            )

        raster = clear_room(raster)
        raster = self.jr.render_at(raster, 0, room_y, self.SHAPE_MASKS["room_bg_0"])
        raster = clear_hole(raster, 147, 149, 72, 88)

        raster = jax.lax.cond(
            room_id == 4,
            lambda r: stamp_room(r, self.SHAPE_MASKS["room_bg_1"]),
            lambda r: r,
            raster,
        )

        raster = jax.lax.cond(
            room_id == 12,
            lambda r: clear_hole(stamp_room(r, self.SHAPE_MASKS["room_bg_3"]), 147, 149, 72, 88),
            lambda r: r,
            raster,
        )

        raster = jax.lax.cond(
            jnp.isin(room_id, jnp.array([25, 26, 28, 30, 32])),
            lambda r: stamp_room(r, self.SHAPE_MASKS["room_bg_4"]),
            lambda r: r,
            raster,
        )

        raster = jax.lax.cond(
            jnp.isin(room_id, jnp.array([10, 11, 14])),
            lambda r: clear_hole(stamp_room(r, self.SHAPE_MASKS["room_bg_2"]), 48, 149, 72, 88),
            lambda r: r,
            raster,
        )

        raster = jax.lax.cond(
            room_id == 13,
            lambda r: stamp_room(r, self.SHAPE_MASKS["room_bg_2"]),
            lambda r: r,
            raster,
        )

        mask_l2 = jnp.where(self.SHAPE_MASKS["room_bg_level2_base"] == 1, self.LEVEL2_PLATFORM_ID, self.SHAPE_MASKS["room_bg_level2_base"])
        mask_l2_room0 = jnp.where(self.SHAPE_MASKS["room_bg_level2_room0"] == 1, self.LEVEL2_PLATFORM_ID, self.SHAPE_MASKS["room_bg_level2_room0"])
        mask_l2_room6 = jnp.where(self.SHAPE_MASKS["room_bg_level2_room6"] == 1, self.LEVEL2_PLATFORM_ID, self.SHAPE_MASKS["room_bg_level2_room6"])
        mask_l2_pit = jnp.where(self.SHAPE_MASKS["room_bg_level2_pit"] == 1, self.LEVEL2_PLATFORM_ID, self.SHAPE_MASKS["room_bg_level2_pit"])

        raster = jax.lax.cond(room_id == 18, lambda r: stamp_room(r, mask_l2), lambda r: r, raster)
        raster = jax.lax.cond(room_id == 17, lambda r: stamp_room(r, mask_l2_room0), lambda r: r, raster)
        raster = jax.lax.cond(room_id == 19, lambda r: stamp_room(r, mask_l2_pit), lambda r: r, raster)
        raster = jax.lax.cond(
            jnp.isin(room_id, jnp.array([27, 29, 31])),
            lambda r: stamp_room(r, self.SHAPE_MASKS["room_bg_pit_original"]),
            lambda r: r,
            raster,
        )

        raster = jax.lax.cond(
            jnp.isin(room_id, jnp.array([20, 22])),
            lambda r: clear_hole(stamp_room(r, mask_l2), 48, 149, 72, 88),
            lambda r: r,
            raster,
        )

        raster = jax.lax.cond(room_id == 21, lambda r: stamp_room(r, mask_l2), lambda r: r, raster)

        raster = jax.lax.cond(room_id == 23, lambda r: stamp_room(r, mask_l2_room6), lambda r: r, raster)

        raster = jax.lax.cond(room_id == 24, lambda r: stamp_room(r, self.SHAPE_MASKS["room_bg_bonus"]), lambda r: r, raster)

        # Measured top-floor band in rooms5/13/20 starts at screen93.
        # Move its visible surface consistently with the collision line.
        raster = jax.lax.cond(
            jnp.isin(room_id, jnp.array([3, 5, 10, 11, 13, 14, 18, 20, 21, 22, 24, 25, 26, 28, 30, 32])),
            lambda r: r.at[room_y + 46:room_y + 51, 4:156].set(r[room_y + 47:room_y + 52, 4:156]),
            lambda r: r, raster)

        # Match the static pit ledges to the measured dynamic-floor bounds.
        pit_band = jnp.where(jnp.logical_or(jnp.arange(160) < 36, jnp.arange(160) >= 124),
                             self.LEVEL2_PLATFORM_ID, self.jr.TRANSPARENT_ID)
        raster = jax.lax.cond(jnp.isin(room_id, jnp.array([19, 27, 29, 31])),
            lambda r: r.at[room_y + 46:room_y + 52, :].set(jnp.broadcast_to(pit_band, (6, 160))),
            lambda r: r, raster)

        left_wall_color = jnp.where(room_id == 19, self.LADDER_ID,
                                    jnp.where(room_id == 30, self.ORANGE_LADDER_ID,
                                              jnp.where(room_id == 17, self.LEVEL2_PLATFORM_ID, 1)))
        raster = jax.lax.cond(
            jnp.isin(room_id, jnp.array([3, 10, 19, 30])),
            lambda r: draw_wall(r, 0, 6, 48, left_wall_color),
            lambda r: r,
            raster,
        )
        raster = jax.lax.cond(room_id == 17, lambda r: draw_wall(r, 0, 6, 149, left_wall_color), lambda r: r, raster)

        right_wall_color = jnp.where(room_id == 18, self.LADDER_ID,
                                     jnp.where(room_id == 29, self.DEEP_BLUE_PLATFORM_ID,
                                               jnp.where(room_id == 23, self.LEVEL2_PLATFORM_ID, 1)))
        raster = jax.lax.cond(
            jnp.isin(room_id, jnp.array([5, 14, 18, 32, 29])),
            lambda r: draw_wall(r, 156, 6, 48, right_wall_color),
            lambda r: r,
            raster,
        )
        raster = jax.lax.cond(room_id == 23, lambda r: draw_wall(r, 156, 6, 149, right_wall_color), lambda r: r, raster)

        return raster

    def _build_room_background(self, room_id: int, room_state: MontezumaRevengeState) -> jnp.ndarray:
        # Everything except ladders and ropes depends on room_id alone and is
        # precomputed once per room; ladders and ropes still come from the state.
        in_range = jnp.logical_and(room_id >= 0, room_id < self.consts.MAX_ROOMS)
        raster = self.static_room_backgrounds[jnp.where(in_range, room_id, self.consts.MAX_ROOMS)]
        return self._draw_ladders_and_ropes(raster, room_id, room_state)

    def _draw_ladders_and_ropes(self, raster: jnp.ndarray, room_id, room_state: MontezumaRevengeState) -> jnp.ndarray:
        # Each shape is a full-raster boolean mask (same geometry as the shared
        # draw_rects/draw_ladders helpers), combined with plain `where`s instead
        # of per-case branches: under vmap a lax.cond/switch evaluates and
        # selects every branch's full frame, while elementwise masks fuse.
        rect_mask = self._rects_mask

        def rung_mask(pos, size):
            return self._ladder_rungs_mask(pos, size, 2, 5)

        def paint(r, mask, color):
            return jnp.where(mask, jnp.asarray(color, dtype=r.dtype), r)

        is_layer_2 = jnp.isin(room_id, jnp.array([10, 11, 12, 14]))
        is_room_orange_ladder = jnp.isin(room_id, jnp.array([28, 30, 31]))
        ladder_width = 16
        for i in range(self.consts.MAX_LADDERS_PER_ROOM):
            x = room_state.ladders_x[i]
            top = room_state.ladders_top[i] + 45
            bottom = room_state.ladders_bottom[i] + 47
            bottom = jnp.where(jnp.logical_and(room_id == 4, room_state.ladders_bottom[i] == 130), bottom + 3, bottom)
            bottom = jnp.where(jnp.logical_and(room_id == 23, room_state.ladders_bottom[i] == 150), bottom - 3, bottom)
            active = room_state.ladders_active[i] == 1

            # Regular ladder: two rails, then rungs, in one color.
            rail_pos = jnp.array([[x, top], [x + ladder_width - 4, top]])
            rail_size = jnp.array([[4, bottom - top], [4, bottom - top]])
            # The start-room rails and rungs have different scanline phases.
            # ALE places the first rungs at y=101/144, leaving five empty
            # rows below the platform, and no rung at the side-ladder feet.
            rung_top = top + jnp.where(room_id == 4, 6, 4)
            rung_bottom = jnp.where(
                jnp.logical_and(room_id == 4, room_state.ladders_bottom[i] == 130),
                bottom - 3,
                bottom,
            )
            rung_pos = jnp.array([[x, rung_top]])
            rung_size = jnp.array([[ladder_width, rung_bottom - rung_top]])
            regular_mask = jnp.logical_or(rect_mask(rail_pos, rail_size), rung_mask(rung_pos, rung_size))

            # Long ladder: a background block, then rails and rungs.
            long_top = top - 1
            long_height = bottom - long_top
            long_bg_mask = rect_mask(jnp.array([[x - 4, long_top]]), jnp.array([[24, long_height]]))
            long_mask = jnp.logical_or(
                rect_mask(jnp.array([[x, long_top], [x + 16 - 4, long_top]]),
                          jnp.array([[4, long_height], [4, long_height]])),
                rung_mask(jnp.array([[x, long_top + 4]]), jnp.array([[16, long_height - 4]])))

            is_long_ladder = jnp.logical_and(jnp.isin(room_id, jnp.array([3, 5])), i == 0)
            is_long_ladder_l2 = jnp.logical_and(is_layer_2, i == 0)
            is_small_yellow = jnp.logical_or(
                jnp.logical_and(room_id == 11, i == 1),
                jnp.logical_and(room_id == 13, i == 0)
            )
            ladder_draw_case = jnp.where(is_layer_2, 1, 0)
            ladder_draw_case = jnp.where(is_small_yellow, 2, ladder_draw_case)
            ladder_draw_case = jnp.where(is_long_ladder_l2, 3, ladder_draw_case)
            ladder_draw_case = jnp.where(is_long_ladder, 4, ladder_draw_case)
            ladder_draw_case = jnp.where(is_room_orange_ladder, 5, ladder_draw_case)

            # Cases: regular L1, regular L2, small yellow, long L2, long L1, orange.
            ladder_color = jnp.array([
                self.LADDER_ID, self.LADDER_ID_L2, self.YELLOW_LADDER_ID,
                self.YELLOW_LADDER_ID, self.BLUE_LADDER_ID, self.ORANGE_LADDER_ID,
            ])[ladder_draw_case]
            long_bg_color = jnp.where(ladder_draw_case == 3, self.LADDER_ID_L2, self.LADDER_ID)
            is_long = jnp.logical_or(ladder_draw_case == 3, ladder_draw_case == 4)

            raster = paint(raster, active & is_long & long_bg_mask, long_bg_color)
            raster = paint(raster, active & jnp.where(is_long, long_mask, regular_mask), ladder_color)

        widths = rope_widths(room_state)
        for i in range(self.consts.MAX_ROPES_PER_ROOM):
            x = room_state.ropes_x[i]
            top = room_state.ropes_top[i] + 47
            bottom = room_state.ropes_bottom[i] + 47
            # ALE's start-room rope ends just above the conveyor row.
            rope_mask = rect_mask(jnp.array([[x, top]]),
                                  jnp.array([[widths[i], bottom - top + jnp.where(room_id == 4, 0, 1)]]))
            raster = paint(raster, (room_state.ropes_active[i] == 1) & rope_mask, self.DOOR_ID)

        return raster

    @partial(jax.jit, static_argnums=(0,))
    def _render_hook_pre_render(self, state: MontezumaRevengeState) -> MontezumaRevengeState:
        """Hook called at the very beginning of render() to allow state modification."""
        return state

    @partial(jax.jit, static_argnums=(0,))
    def _render_hook_post_ui(self, raster: jnp.ndarray, state: MontezumaRevengeState) -> jnp.ndarray:
        """Hook called at the very end of render() to allow drawing on top of the final frame."""
        return raster

    @partial(jax.jit, static_argnums=(0,))
    def render(self, state: MontezumaRevengeState) -> jnp.ndarray:
        # Under vmap every lax.cond/switch evaluates all branches and selects
        # between full frames, so draws below avoid branching on state.
        # A sprite that should not appear is stamped with an all-transparent
        # mask instead: render_at then writes back the slice it read, which
        # leaves the frame unchanged.
        # Apply pre-render hook
        state = self._render_hook_pre_render(state)
        T = self.jr.TRANSPARENT_ID

        def stamp(raster, x, y, mask, visible, **kwargs):
            return self.jr.render_at(raster, x, y, jnp.where(visible, mask, T), **kwargs)

        # Select the precomputed static room background.
        if self.pre_load_rooms:
            background_raster = self.room_backgrounds[state.room_id]
        else:
            background_raster = self._build_room_background(state.room_id, state) 
        background_before_dark = background_raster
        room_y = 47

        # DARK ROOM LOGIC
        is_dark_room = jnp.isin(state.room_id, jnp.array([25, 26, 27, 28, 29, 30, 31, 32]))
        has_torch = state.inventory[2] == 1
        is_rendered_dark = jnp.logical_and(is_dark_room, jnp.logical_not(has_torch))
        background_raster = jnp.where(jnp.logical_and(is_rendered_dark, self._room_area_mask),
                                      jnp.asarray(0, dtype=background_raster.dtype), background_raster)

        # Add lava rendering for ROOM_2_3 (room_id 19) and ROOM_3_7 (room_id 31)
        lava_y_start = 76
        lava_y_end = 124 # gap ends at 123
        # scale the coords
        lava_y_start_scaled = int(self.jr.config.height_scaling * lava_y_start)
        lava_y_end_scaled = int(self.jr.config.height_scaling * lava_y_end)
        anim_frame = jnp.mod(state.frame_count // 8, 4)
        row_indices = jnp.arange(lava_y_end_scaled - lava_y_start_scaled)
        band_indices = row_indices // 2
        color_indices = (band_indices // 9) + self.PIT_PATTERN[anim_frame][jnp.mod(band_indices, 9)]
        band_color_ids = self.PIT_COLOR_IDS[color_indices]
        lava_width = int(self.jr.config.width_scaling * 160)
        # Equivalent to render_at(background, 0, room_y + lava_y_start, <band
        # colors tiled to lava_width>), computed per pixel: same scaled start,
        # same clamping into the raster.
        lava_h = lava_y_end_scaled - lava_y_start_scaled
        raster_h, raster_w = background_raster.shape[:2]
        lava_y = jnp.int32(room_y + lava_y_start)
        if self.jr.config.width_scaling == 1.0 and self.jr.config.height_scaling == 1.0:
            lava_top = lava_y
        else:
            lava_top = jnp.round(lava_y * self.jr.config.height_scaling).astype(jnp.int32)
        lava_top = jnp.clip(lava_top, 0, raster_h - lava_h)
        lava_left = max(0, min(0, raster_w - lava_width))
        lava_rows = jnp.arange(raster_h)
        in_lava_rows = (lava_rows >= lava_top) & (lava_rows < lava_top + lava_h)
        row_color = band_color_ids[jnp.clip(lava_rows - lava_top, 0, lava_h - 1)]
        lava_cols = jnp.arange(raster_w)
        in_lava_cols = (lava_cols >= lava_left) & (lava_cols < lava_left + lava_width)
        lava_pixel = ((in_lava_rows & (row_color != self.jr.TRANSPARENT_ID))[:, None] & in_lava_cols[None, :])
        lava_raster = jnp.where(lava_pixel, row_color.astype(background_raster.dtype)[:, None], background_raster)
        is_lava_room = jnp.any(state.room_id == jnp.array([19, 31, 27, 29]))
        raster = jnp.where(jnp.logical_and(is_lava_room, background_before_dark == 0),
                           lava_raster, background_raster)

        # Draw Lasers - vectorized to draw all lasers at once
        laser_active_now = jnp.logical_or(state.level == 2,
            jnp.logical_and(jnp.greater_equal(state.laser_cycle, 0), jnp.less(state.laser_cycle, 92)))
        laser_offset = jnp.mod(state.laser_cycle, 4)
        # Compute stripe j values (40 pixels high, 4-pixel spacing with offset)
        start_j = jnp.mod(4 - laser_offset, 4) - 4
        k_idx = jnp.arange(11)
        j_vals = start_j + k_idx * 4  # shape: (11,)
        # Broadcast laser positions and active states across all lasers and stripes
        # Shape: (MAX_LASERS_PER_ROOM, 11)
        x_per_laser = jnp.tile(state.lasers_x[:, None], (1, 11))
        j_vals_per_laser = jnp.tile(j_vals[None, :], (self.consts.MAX_LASERS_PER_ROOM, 1))
        active_per_laser = jnp.tile(
            jnp.logical_and(state.lasers_active == 1, laser_active_now)[:, None],
            (1, 11)
        )
        # Check validity: stripe within [0, 40) range AND laser is active
        valid = jnp.logical_and(
            jnp.logical_and(j_vals_per_laser >= 0, j_vals_per_laser < 40),
            active_per_laser
        )
        # Build positions and sizes
        pos_x = jnp.where(valid, x_per_laser, -1)
        pos_y = jnp.where(valid, 54 + j_vals_per_laser, -1)
        sizes = jnp.where(valid, 4, 1)
        # Flatten all positions and draw in one call
        pos_flat = jnp.stack([pos_x.flatten(), pos_y.flatten()], axis=-1)
        size_flat = jnp.stack([sizes.flatten(), jnp.ones_like(sizes.flatten())], axis=-1)
        laser_mask = self._rects_mask(pos_flat, size_flat)
        raster = jnp.where(jnp.logical_and(jnp.any(state.lasers_active == 1), laser_mask),
                           jnp.asarray(self.LASER_ID, dtype=raster.dtype), raster)

        # Draw Platforms
        # Pre-compute room state checks (same for all platforms in this frame)
        platform_active_now = jnp.less(state.platform_cycle, self.consts.PLATFORM_ACTIVE_DURATION)
        is_pit_room = jnp.isin(state.room_id, jnp.array([19, 27, 29, 31]))
        is_layer_2_room = jnp.logical_or(state.room_id == 17, jnp.logical_or(state.room_id == 18, state.room_id == 19))
        is_deep_blue_room = jnp.any(state.room_id == jnp.array([31, 27, 29]))
        p_color = jax.lax.select(is_layer_2_room, self.LEVEL2_PLATFORM_ID, self.LADDER_ID_L2)
        p_color = jax.lax.select(is_deep_blue_room, self.DEEP_BLUE_PLATFORM_ID, p_color)
        anim_idx_platform = (state.frame_count // 8) % 2

        # Pit-room tile, repeated horizontally (up to 12 tiles).
        pit_tile = self.SHAPE_MASKS["pitroom_dropout_floor"][anim_idx_platform]
        pit_tile = jnp.concatenate([pit_tile, pit_tile[0:1, :]], axis=0)
        pit_tile = jnp.where(pit_tile != T, p_color, T)
        pit_tile_w = pit_tile.shape[1]
        pit_total = jnp.tile(pit_tile, (1, 12))
        pit_x_indices = jnp.arange(pit_total.shape[1])
        # Single dropout-floor sprite for other rooms.
        other_tile = self.SHAPE_MASKS["dropout_floor"][anim_idx_platform]
        other_tile = jnp.where(other_tile != T, p_color, T)
        other_tile_w = other_tile.shape[1]
        other_x_indices = jnp.arange(other_tile.shape[1])

        for i in range(self.consts.MAX_PLATFORMS_PER_ROOM):
            is_active = jnp.logical_and(state.platforms_active[i] == 1, platform_active_now)
            px, py = state.platforms_x[i], state.platforms_y[i] + 47
            # Original tiles are 8px (pit) / 12px (other) wide, mapped to the scaled tile width.
            pit_mask = jnp.where((pit_x_indices < (state.platforms_width[i] // 8) * pit_tile_w)[None, :], pit_total, T)
            other_mask = jnp.where((other_x_indices < (state.platforms_width[i] // 12) * other_tile_w)[None, :], other_tile, T)
            raster = stamp(raster, px, py, pit_mask, jnp.logical_and(is_active, is_pit_room))
            raster = stamp(raster, px, py, other_mask, jnp.logical_and(is_active, jnp.logical_not(is_pit_room)))

        # Draw Conveyors
        # Pre-compute room state check and animation (same for all conveyors in this frame)
        anim_idx = jnp.less(jnp.mod(state.frame_count, 16), 8)
        is_layer_2 = jnp.isin(state.room_id, jnp.array([10, 11, 12, 14]))
        c_color = jax.lax.select(is_layer_2, self.LADDER_ID_L2, self.LADDER_ID)
        base_mask = self.SHAPE_MASKS["conveyor"]
        conveyor_mask = jnp.where(
            base_mask != T,
            jnp.asarray(c_color, dtype=base_mask.dtype),
            jnp.asarray(T, dtype=base_mask.dtype),
        )
        for i in range(self.consts.MAX_CONVEYORS_PER_ROOM):
            # The conveyor graphic begins one row below its collision surface
            # in the start room; otherwise it obscures the ladder's last row.
            raster = stamp(raster, state.conveyors_x[i], state.conveyors_y[i] + 47, conveyor_mask,
                           state.conveyors_active[i] == 1, flip_vertical=anim_idx)

        # Recolor geometry only. Player/enemy/item sprites and the HUD retain
        # their own palette, and collision masks never depend on this lookup.
        if not self.consts.CUSTOM_ROOMS:
            color_map = self.temple_color_maps[jnp.clip(state.level, 0, 2), state.room_id]
            raster = color_map[raster]

        # Draw Items
        # Animate torch with two sprites, alternating every 8 frames
        item_masks = (self.SHAPE_MASKS['key'], self.SHAPE_MASKS['gem'], self.SHAPE_MASKS['amulet'],
                      self.SHAPE_MASKS['sword'], self.SHAPE_MASKS['torch'][jnp.mod(state.frame_count // 8, 2)])
        for i in range(self.consts.MAX_ITEMS_PER_ROOM):
            x = state.items_x[i]
            y = state.items_y[i] + 47

            is_bonus_gem = jnp.logical_and(state.room_id == 24, state.items_type[i] == 1)
            is_flicker_off = jnp.logical_and(is_bonus_gem, jnp.mod(state.frame_count, 2) == 0)
            should_render = jnp.logical_and(state.items_active[i] == 1, jnp.logical_not(is_flicker_off))

            # Hide gems/coins (type 1) if in a dark room without a torch
            is_hidden_gem = jnp.logical_and(state.items_type[i] == 1, is_rendered_dark)
            should_render = jnp.logical_and(should_render, jnp.logical_not(is_hidden_gem))

            # Item type: key, gem, amulet, sword, torch (clamped like lax.switch).
            item_type = jnp.clip(state.items_type[i], 0, len(item_masks) - 1)
            for type_idx, mask in enumerate(item_masks):
                raster = stamp(raster, x, y, mask, jnp.logical_and(should_render, item_type == type_idx))

        # Draw Doors
        for i in range(self.consts.MAX_DOORS_PER_ROOM):
            is_active = jnp.logical_and(state.doors_active[i] == 1, jnp.logical_not(is_rendered_dark))
            # The start-room door bars occupy the inner half of each opening.
            door_inset = jnp.where(state.doors_x[i] < self.consts.WIDTH // 2, 4, -4)
            door_x = state.doors_x[i] + jnp.where(state.room_id == 4, door_inset, 0)
            raster = stamp(raster, door_x, state.doors_y[i] + 47, self.SHAPE_MASKS["door"], is_active)

        # Draw Enemies
        bounce_offsets = enemy_bounce_offsets(state, self.consts)
        # Neutralize (gray out) enemies if amulet is active
        is_neutralized = state.amulet_time > 0

        def gray_out(mask):
            return jnp.where(mask != T, self.GRAY_ID, T)

        for i in range(self.consts.MAX_ENEMIES_PER_ROOM):
            anim_idx = jax.lax.select(state.enemies_bouncing[i] == 1, 0, jnp.mod(state.enemies_x[i], 16))
            # Native ALE room-4 traces rotate the left-moving skull by one
            # sprite every two horizontal pixels (x=90/89: 8, x=88/87: 7).
            # Keep the other rooms and bouncing animations on their existing
            # path until their sprite phases have been measured separately.
            start_room_skull = jnp.logical_and(
                state.room_id == 4,
                jnp.logical_and(state.enemies_direction[i] == -1, state.enemies_bouncing[i] == 0),
            )
            anim_idx = jnp.where(
                start_room_skull,
                jnp.mod(jnp.floor_divide(state.enemies_x[i] + 1, 2) + 11, 16),
                anim_idx,
            )

            spider_anim = jnp.mod(jnp.floor_divide(state.frame_count, 7), 2)
            spider_mask = jnp.where(spider_anim == 1,
                jnp.flip(self.SHAPE_MASKS["spider"], axis=1), self.SHAPE_MASKS["spider"])

            snake_anim = jnp.mod(jnp.floor_divide(state.frame_count, 7), 2)
            base_snake_mask = self.SHAPE_MASKS["snake"][snake_anim]
            snake_mask = jnp.where(state.enemies_direction[i] == -1,
                jnp.flip(base_snake_mask, axis=1), base_snake_mask)

            skull_mask = self.SHAPE_MASKS["skull"][jnp.where(state.enemies_bouncing[i] == 1, 0, anim_idx)]
            skull_mask = jnp.where(jnp.logical_and(state.level == 2, state.room_id == 3),
                skull_mask.at[-1, :].set(T), skull_mask)
            native_rolling = jnp.logical_and(state.level == 2,
                jnp.logical_and(i == 0, jnp.isin(state.room_id, jnp.array([4,12,27]))))
            skull_mask = jnp.where(native_rolling,
                self.SHAPE_MASKS["skull"][state.rolling_skull_phase], skull_mask)
            skull_mask = jnp.where(jnp.logical_and(native_rolling, state.native_rolling_direction < 0),
                jnp.flip(skull_mask, axis=1), skull_mask)

            spider_mask = jax.lax.select(is_neutralized, gray_out(spider_mask).astype(spider_mask.dtype), spider_mask)
            snake_mask = jax.lax.select(is_neutralized, gray_out(snake_mask).astype(snake_mask.dtype), snake_mask)
            skull_mask = jax.lax.select(is_neutralized, gray_out(skull_mask).astype(skull_mask.dtype), skull_mask)

            visible = jnp.logical_and(state.enemies_active[i] == 1, state.transition_pending == 0)
            ex = state.enemies_x[i]
            ey = state.enemies_y[i] + 47 - bounce_offsets[i]
            is_spider = state.enemies_type[i] == 3
            is_snake = state.enemies_type[i] == 4
            raster = stamp(raster, ex, ey, spider_mask, jnp.logical_and(visible, is_spider))
            raster = stamp(raster, ex, ey, snake_mask, jnp.logical_and(visible, is_snake))
            raster = stamp(raster, ex, ey, skull_mask,
                           jnp.logical_and(visible, jnp.logical_not(jnp.logical_or(is_spider, is_snake))))

        # Draw Player
        is_walking = jnp.logical_and(state.player_vx != 0, jnp.logical_and(state.is_climbing == 0, jnp.logical_and(state.is_jumping == 0, state.is_falling == 0)))
        is_laddering = jnp.logical_and(state.is_climbing == 1, state.last_rope == -1)
        is_roping = jnp.logical_and(state.is_climbing == 1, state.last_rope != -1)
        # FIRE first prepares the jump without changing the standing pose.
        is_in_air = jnp.logical_or(
            jnp.logical_and(state.is_jumping == 1, state.jump_counter > 0),
            state.is_falling == 1,
        )

        walk_anim = jnp.mod(jnp.floor_divide(state.native_frame_count + 67, 4), 2)
        ladder_anim = jnp.mod(jnp.floor_divide(state.player_y, 4), 2)
        rope_anim = jnp.mod(jnp.floor_divide(state.player_y, 4), 2)

        player_sprite_idx = jnp.array(0)
        player_sprite_idx = jnp.where(is_walking, 1 + walk_anim, player_sprite_idx)
        player_sprite_idx = jnp.where(is_laddering, 3 + ladder_anim, player_sprite_idx)
        player_sprite_idx = jnp.where(is_roping, 5 + rope_anim, player_sprite_idx)
        player_sprite_idx = jnp.where(is_in_air, 7, player_sprite_idx)
        
        is_dying = state.death_timer > 0
        death_anim_frame = jnp.mod(jnp.floor_divide(state.death_timer, 8), 2)
        death_base_idx = jnp.where(state.death_type == 1, 8, 10)
        player_sprite_idx = jnp.where(is_dying, death_base_idx + death_anim_frame, player_sprite_idx)
        
        # Standing sprite (0) faces right, flip if facing left.
        # Walking (1, 2) and jumping (7) sprites face left natively, flip if facing right.
        flip_player = jax.lax.select(
            jnp.logical_or(jnp.logical_or(player_sprite_idx == 1, player_sprite_idx == 2), player_sprite_idx == 7),
            state.player_dir == 1,
            jax.lax.select(
                player_sprite_idx == 0,
                state.player_dir == -1,
                False
            )
        )
        
        player_mask = self.SHAPE_MASKS["player"][player_sprite_idx]
        # Preserve the existing custom-room climb renderer independently
        # of the measured native pointer pipeline below.
        custom_climb_render = jnp.logical_and(self.consts.CUSTOM_ROOMS,
            jnp.logical_and(state.level == 2, jnp.logical_and(~is_dying,
                jnp.logical_or(state.is_climbing == 1,
                    jnp.logical_and(state.collision_player_pose >= 3, state.collision_player_pose <= 6)))))
        custom_mask = self.SHAPE_MASKS["player"][state.collision_player_pose]
        custom_flip = jnp.where(jnp.isin(state.collision_player_pose, jnp.array([1,2,7])),
            state.collision_player_dir == 1, state.collision_player_dir == -1)
        player_mask = jnp.where(custom_climb_render, custom_mask, player_mask)
        flip_player = jnp.where(custom_climb_render, custom_flip, flip_player)
        render_x = jnp.where(custom_climb_render, state.collision_player_x, state.player_x)
        custom_y_offset = jnp.isin(state.collision_player_pose, jnp.array([3,4])).astype(jnp.int32) * 2
        render_y = jnp.where(custom_climb_render,
            state.collision_player_y + custom_y_offset, state.player_y)
        # A native frame draws the old graphics pointer at the pre-movement
        # coordinates. Walking uses the original eight-column bitmap; ladder
        # and measured beam kernels draw one scanline below the gameplay Y.
        retained_render = jnp.logical_and(not self.consts.CUSTOM_ROOMS,
            jnp.logical_and(jnp.logical_or(~is_dying, state.render_ladder_death),
                state.render_player_x >= 0))
        visible_pose = state.render_player_pose
        retained_mask = self.SHAPE_MASKS["player"][visible_pose]
        retained_mask = jnp.where(visible_pose == 2, self.ORIGINAL_WALK_1, retained_mask)
        retained_flip = jnp.where(jnp.isin(visible_pose, jnp.array([1,2,7])),
            state.render_player_dir == 1,
            jnp.logical_and(visible_pose == 0, state.render_player_dir == -1))
        retained_flip = jnp.logical_or(retained_flip,
            jnp.isin(visible_pose, jnp.array([10,11])))
        player_mask = jnp.where(retained_render, retained_mask, player_mask)
        flip_player = jnp.where(retained_render, retained_flip, flip_player)
        render_x = jnp.where(retained_render, state.render_player_x, render_x)
        beam_walk = jnp.logical_and(state.level == 2,
            jnp.logical_and(jnp.isin(state.room_id, jnp.array([3,14,21])),
                jnp.isin(visible_pose, jnp.array([0,1,2]))))
        pose_y_offset = jnp.logical_or(
            jnp.isin(visible_pose, jnp.array([3,4])), beam_walk).astype(jnp.int32)
        render_y = jnp.where(retained_render,
            state.render_player_y + pose_y_offset, render_y)
        raster = self.jr.render_at(raster, render_x, render_y + 47, player_mask, flip_horizontal=flip_player)

        # The HUD (score, lives, inventory) is drawn on the top strip of rows,
        # which fully contains every HUD sprite, and written back once. Each
        # stamp then copies a strip instead of the whole frame.
        full_raster = raster
        raster = full_raster[:self._hud_strip_h]

        # Render Score
        score = state.score

        k_100_sprite_index = jnp.mod(jnp.floor_divide(score, jnp.array([100000])), 10) + 1
        k_10_sprite_index = jnp.mod(jnp.floor_divide(score, jnp.array([10000])), 10) + 1
        thousands_sprite_index = jnp.mod(jnp.floor_divide(score, jnp.array([1000])), 10) + 1
        hundreds_sprite_index = jnp.mod(jnp.floor_divide(score, jnp.array([100])), 10) + 1
        tens_sprite_index = jnp.mod(jnp.floor_divide(score, jnp.array([10])), 10) + 1
        ones_sprite_index = jnp.add(jnp.mod(score, jnp.array([10])), 1)

        # Remove leading zeroes
        leading_zeros = jnp.array([
            k_100_sprite_index == 1,
            k_10_sprite_index == 1,
            thousands_sprite_index == 1,
            hundreds_sprite_index == 1,
            tens_sprite_index == 1
        ])
        mask = jnp.cumprod(leading_zeros)

        k_100_sprite_index = jnp.where(mask[0], 0, k_100_sprite_index)[0]
        k_10_sprite_index = jnp.where(mask[1], 0, k_10_sprite_index)[0]
        thousands_sprite_index = jnp.where(mask[2], 0, thousands_sprite_index)[0]
        hundreds_sprite_index = jnp.where(mask[3], 0, hundreds_sprite_index)[0]
        tens_sprite_index = jnp.where(mask[4], 0, tens_sprite_index)[0]
        ones_sprite_index = ones_sprite_index[0]

        def render_digit(raster, index, digit_idx):
            mask = self.digit_masks[digit_idx]
            x = self.consts.SCORE_X + index * (self.consts.DIGIT_WIDTH + self.consts.DIGIT_OFFSET)
            y = self.consts.SCORE_Y
            return self.jr.render_at(raster, x, y, mask)

        raster = render_digit(raster, 0, k_100_sprite_index)
        raster = render_digit(raster, 1, k_10_sprite_index)
        raster = render_digit(raster, 2, thousands_sprite_index)
        raster = render_digit(raster, 3, hundreds_sprite_index)
        raster = render_digit(raster, 4, tens_sprite_index)
        raster = render_digit(raster, 5, ones_sprite_index)

        # Render Lives
        life_mask = self.SHAPE_MASKS["life"]
        life_spacing = life_mask.shape[1] + 1
        for i in range(self._hud_slot_count(self.consts.ITEMBAR_LIFES_STARTING_X, life_spacing, life_mask)):
            x = self.consts.ITEMBAR_LIFES_STARTING_X + i * life_spacing
            raster = stamp(raster, x, self.consts.LIFES_STARTING_Y, life_mask, i < state.lives)

        # Render Inventory (Keys), then swords after the keys
        key_mask = self.SHAPE_MASKS["key"]
        for i in range(self._hud_slot_count(self.consts.ITEMBAR_LIFES_STARTING_X, 8, key_mask)):
            x = self.consts.ITEMBAR_LIFES_STARTING_X + i * 8
            raster = stamp(raster, x, self.consts.ITEMBAR_STARTING_Y, key_mask, i < state.inventory[0])

        sword_mask = self.SHAPE_MASKS["sword"]
        for i in range(self._hud_slot_count(self.consts.ITEMBAR_LIFES_STARTING_X, 8, sword_mask)):
            offset = state.inventory[0] + i
            x = self.consts.ITEMBAR_LIFES_STARTING_X + offset * 8
            raster = stamp(raster, x, self.consts.ITEMBAR_STARTING_Y, sword_mask, i < state.inventory[1])

        # Render Torch
        # Use only the first sprite (torch_1) for HUD display
        torch_offset = state.inventory[0] + state.inventory[1]
        raster = stamp(raster, self.consts.ITEMBAR_LIFES_STARTING_X + torch_offset * 8, self.consts.ITEMBAR_STARTING_Y,
                       self.SHAPE_MASKS["torch"][0], state.inventory[2] == 1)

        # Render Amulet
        amulet_offset = state.inventory[0] + state.inventory[1] + state.inventory[2]
        raster = stamp(raster, self.consts.ITEMBAR_LIFES_STARTING_X + amulet_offset * 8, self.consts.ITEMBAR_STARTING_Y,
                       self.SHAPE_MASKS["amulet"], state.inventory[3] == 1)

        raster = full_raster.at[:self._hud_strip_h].set(raster)

        # Apply post-ui hook
        raster = self._render_hook_post_ui(raster, state)

        return self.jr.render_from_palette(raster, self.PALETTE) 

    def _scaled_rects(self, positions, sizes):
        """Per-rectangle row and column masks with draw_rects' scaling and hiding rule."""
        width_scale = self.config.width_scaling
        height_scale = self.config.height_scaling
        pos_scaled = jnp.stack([
            jnp.round(positions[:, 0] * width_scale),
            jnp.round(positions[:, 1] * height_scale),
        ], axis=1).astype(jnp.int32)
        size_scaled = jnp.stack([
            jnp.maximum(1, jnp.round(sizes[:, 0] * width_scale)),
            jnp.maximum(1, jnp.round(sizes[:, 1] * height_scale)),
        ], axis=1).astype(jnp.int32)
        height, width = self.BACKGROUND.shape[:2]
        xs = jnp.arange(width)[None, :]
        ys = jnp.arange(height)[None, :]
        should_draw = (pos_scaled[:, 0] != -1)[:, None]
        cols = (xs >= pos_scaled[:, 0:1]) & (xs < pos_scaled[:, 0:1] + size_scaled[:, 0:1])
        rows = (ys >= pos_scaled[:, 1:2]) & (ys < pos_scaled[:, 1:2] + size_scaled[:, 1:2]) & should_draw
        return rows, cols

    @staticmethod
    def _union_of_products(rows, cols):
        """OR over rectangles of rows[r, :, None] & cols[r, None, :], as an (H, W) mask.

        Written as elementwise ops on broadcast row/column vectors so XLA fuses
        it into the consuming `where` instead of building one frame per rectangle.
        """
        num_rects = rows.shape[0]
        if num_rects <= 4:
            mask = rows[0][:, None] & cols[0][None, :]
            for r in range(1, num_rects):
                mask = mask | (rows[r][:, None] & cols[r][None, :])
            return mask
        # Many rectangles: pack rectangle membership into 32-bit words per row
        # and per column; a pixel is covered iff its row and column words share a bit.
        words = -(-num_rects // 32)
        pad = words * 32 - num_rects
        bit = jnp.left_shift(jnp.uint32(1), jnp.arange(32, dtype=jnp.uint32))

        def pack(m):
            m = jnp.pad(m, ((0, pad), (0, 0))).reshape(words, 32, -1).astype(jnp.uint32)
            return jnp.sum(m * bit[None, :, None], axis=1, dtype=jnp.uint32)

        row_bits, col_bits = pack(rows), pack(cols)
        mask = (row_bits[0][:, None] & col_bits[0][None, :]) != 0
        for k in range(1, words):
            mask = mask | ((row_bits[k][:, None] & col_bits[k][None, :]) != 0)
        return mask

    def _rects_mask(self, positions, sizes):
        """Pixels that jr.draw_rects(raster, positions, sizes, c) would set to c."""
        return self._union_of_products(*self._scaled_rects(positions, sizes))

    def _ladder_rungs_mask(self, positions, sizes, rung_height: int, space_height: int):
        """Pixels that jr.draw_ladders(raster, positions, sizes, rung_height, space_height, c) would set."""
        height_scale = self.config.height_scaling
        width_scale = self.config.width_scaling
        pos_scaled = jnp.round(positions * jnp.array([width_scale, height_scale])).astype(jnp.int32)
        size_scaled = jnp.round(sizes * jnp.array([width_scale, height_scale])).astype(jnp.int32)
        rung_scaled = int(max(1, round(rung_height * height_scale)))
        space_scaled = int(max(0, round(space_height * height_scale)))
        pattern_height = rung_scaled + space_scaled
        height, width = self.BACKGROUND.shape[:2]
        xs = jnp.arange(width)[None, :]
        ys = jnp.arange(height)[None, :]
        y_start = pos_scaled[:, 1:2]
        should_draw = (pos_scaled[:, 0] != -1)[:, None]
        cols = (xs >= pos_scaled[:, 0:1]) & (xs < pos_scaled[:, 0:1] + size_scaled[:, 0:1])
        rows = ((ys >= y_start) & (ys < y_start + size_scaled[:, 1:2])
                & (((ys - y_start) % pattern_height) < rung_scaled) & should_draw)
        return self._union_of_products(rows, cols)

    def _compute_hud_strip_height(self) -> int:
        """Rows from the top that contain every HUD sprite (score, lives, inventory)."""
        height_scale = float(self.config.height_scaling)

        def scaled_y(y):
            if self.config.width_scaling == 1.0 and self.config.height_scaling == 1.0:
                return y
            return int(np.round(np.float32(y) * np.float32(height_scale)))

        item_h = max(int(self.SHAPE_MASKS[name].shape[-2]) for name in ("key", "sword", "torch", "amulet"))
        bottom = max(scaled_y(self.consts.SCORE_Y) + int(self.digit_masks.shape[1]),
                     scaled_y(self.consts.LIFES_STARTING_Y) + int(self.SHAPE_MASKS["life"].shape[0]),
                     scaled_y(self.consts.ITEMBAR_STARTING_Y) + item_h)
        # One spare row covers float rounding of the scaled y.
        return min(int(self.BACKGROUND.shape[0]), bottom + 1)

    def _hud_slot_count(self, start_x: int, spacing: int, mask: jnp.ndarray) -> int:
        """Static number of HUD icon slots that can differ on screen.

        render_at clamps a sprite into the raster, so every icon whose left
        edge is at or past `width - sprite_width` lands on the same pixels.
        Slots beyond the first such one repeat that draw exactly, so looping
        up to it matches a loop over the (unbounded) count for counts >= 0.
        """
        raster_w = self.BACKGROUND.shape[1]
        limit = raster_w - mask.shape[1]
        scale = float(self.config.width_scaling)
        i = 0
        # One extra unit of margin covers float rounding of the scaled x.
        while (start_x + i * spacing) * scale < limit + 1:
            i += 1
        return i + 1
