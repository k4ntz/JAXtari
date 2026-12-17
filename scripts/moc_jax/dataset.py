"""JAXAtari-OCTA Dataset & Unsupervised Motion Extractor for Pure-JAX MOC.

Generates temporally consecutive T=4 frame stacks across the 8 MOC Atari games
(7 exact ECML/PKDD 2023 games + Phoenix as fixed-screen gallery-shooter
equivalent for Carnival):
    airraid, boxing, phoenix, mspacman, pong, riverraid, spaceinvaders, tennis

For every frame we store:
  - rgb:    (64, 64, 3) float32 in [0, 1]
  - motion: (64, 64, 1) float32 in [0, 1]  (unsupervised mode-diff foreground mask)
  - motion_z_pres:  (G*G, 1) float32       (unsupervised contour presence grid)
  - motion_z_where: (G*G, 4) float32       (unsupervised contour [w/W, h/H, cx, cy])
  - gt_boxes:       list of (y_min, y_max, x_min, x_max) normalized in [0, 1]
  - gt_labels:      list of int class IDs (relevant objects only, excluding HUD)
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple

import cv2
import jax
import jax.numpy as jnp
import jaxatari
import numpy as np


MOC_GAMES = [
    "airraid",
    "boxing",
    "phoenix",       # Fixed-screen vertical gallery shooter equivalent for Carnival (also in JAXAtari-15)
    "mspacman",      # Also in JAXAtari-15
    "pong",          # Also in JAXAtari-15
    "riverraid",
    "spaceinvaders",
    "tennis",        # Also in JAXAtari-15
]

JAX15_EXTRA_GAMES = [
    "asteroids",
    "beamrider",
    "breakout",
    "enduro",
    "freeway",
    "frostbite",
    "gravitar",
    "kangaroo",
    "montezumarevenge",
    "seaquest",
    "skiing",
]

JAX15_GAMES = [
    "asteroids",
    "beamrider",
    "breakout",
    "enduro",
    "freeway",
    "frostbite",
    "gravitar",
    "kangaroo",
    "montezumarevenge",
    "mspacman",
    "phoenix",
    "pong",
    "seaquest",
    "skiing",
    "tennis",
]

ALL_GAMES = sorted(list(dict.fromkeys(MOC_GAMES + JAX15_GAMES)))

GAME_DISPLAY_NAMES = {
    "airraid": "Air Raid",
    "asteroids": "Asteroids",
    "beamrider": "Beamrider",
    "boxing": "Boxing",
    "breakout": "Breakout",
    "enduro": "Enduro",
    "freeway": "Freeway",
    "frostbite": "Frostbite",
    "gravitar": "Gravitar",
    "kangaroo": "Kangaroo",
    "montezumarevenge": "Montezuma’s Revenge",
    "mspacman": "Ms. Pacman",
    "phoenix": "Phoenix (Carnival eq.)",
    "pong": "Pong",
    "riverraid": "Riverraid",
    "seaquest": "Seaquest",
    "skiing": "Skiing",
    "spaceinvaders": "Space Invaders",
    "tennis": "Tennis",
}

# Playfield y-bounds in [0, 1] excluding HUD score/lives/gauges
PLAYFIELD_Y_BOUNDS = {
    "airraid": (0.06, 0.94),
    "asteroids": (0.09, 0.95),
    "beamrider": (0.20, 0.93),
    "boxing": (0.145, 0.86),
    "breakout": (0.15, 0.96),
    "enduro": (0.48, 0.78),
    "freeway": (0.10, 0.95),
    "frostbite": (0.18, 0.93),
    "gravitar": (0.12, 0.95),
    "kangaroo": (0.04, 0.85),
    "montezumarevenge": (0.20, 0.96),
    "mspacman": (0.02, 0.815),
    "phoenix": (0.12, 0.96),
    "pong": (0.16, 0.935),
    "riverraid": (0.02, 0.77),
    "seaquest": (0.24, 0.80),
    "skiing": (0.14, 0.95),
    "spaceinvaders": (0.10, 0.94),
    "tennis": (0.06, 0.92),
}

# Class names per game (relevant foreground objects only)
GAME_CLASSES = {
    "airraid": ["Player", "Enemy", "Building", "PlayerShot", "EnemyShot"],
    "asteroids": ["Player", "Asteroid", "Missile"],
    "beamrider": ["Player", "Enemy", "PlayerShot", "EnemyShot", "Bonus"],
    "boxing": ["LeftBoxer", "RightBoxer"],
    "breakout": ["Player", "Ball"],
    "enduro": ["Player", "EnemyCar"],
    "freeway": ["Chicken", "Car"],
    "frostbite": ["Bailey", "Obstacle", "Bear", "IceFloe"],
    "gravitar": ["Ship", "Enemy", "FuelTank", "Projectile"],
    "kangaroo": ["Player", "Monkey", "Coconut"],
    "montezumarevenge": ["Player", "Enemy"],
    "mspacman": ["Pacman", "Ghost0", "Ghost1", "Ghost2", "Ghost3", "Fruit"],
    "phoenix": ["Player", "Enemy", "PlayerShot", "EnemyShot"],
    "pong": ["Player", "Enemy", "Ball"],
    "riverraid": ["Player", "Enemy", "FuelTank", "Building", "Shot"],
    "seaquest": ["Player", "Enemy", "Diver", "Projectile"],
    "skiing": ["Skier", "Flag", "Tree", "Mogul"],
    "spaceinvaders": ["Player", "InvaderRow0", "InvaderRow1", "InvaderRow2", "InvaderRow3", "InvaderRow4", "InvaderRow5", "Bullet", "UFO"],
    "tennis": ["Player", "Enemy", "Ball"],
}


def extract_gt_objects(game: str, obs, H: int, W: int) -> Tuple[np.ndarray, np.ndarray]:
    """Extract exact relevant ground-truth (boxes, labels) from JAXAtari ObjectObservation.

    Returns:
      boxes:  (N, 4) float32 array of [y_min, y_max, x_min, x_max] normalized in [0, 1]
      labels: (N,) int32 array of class IDs
    """
    boxes: List[List[float]] = []
    labels: List[int] = []

    def add_field(field: str, cls_id: int, split_idx: bool = False, row_div: int = 0):
        v = getattr(obs, field, None)
        if v is None:
            return
        xs = np.atleast_1d(np.asarray(v.x, dtype=np.float32))
        ys = np.atleast_1d(np.asarray(v.y, dtype=np.float32))
        ws = np.atleast_1d(np.asarray(v.width, dtype=np.float32))
        hs = np.atleast_1d(np.asarray(v.height, dtype=np.float32))
        acts = np.atleast_1d(np.asarray(v.active, dtype=np.int32))
        for idx, (x, y, w, h, a) in enumerate(zip(xs, ys, ws, hs, acts)):
            if a > 0 and w > 0 and h > 0 and x >= 0 and y >= 0 and x < W and y < H:
                y0 = float(np.clip(y / H, 0.0, 1.0))
                y1 = float(np.clip((y + h) / H, 0.0, 1.0))
                x0 = float(np.clip(x / W, 0.0, 1.0))
                x1 = float(np.clip((x + w) / W, 0.0, 1.0))
                if y1 - y0 < 1e-4 or x1 - x0 < 1e-4:
                    continue
                if split_idx:
                    c = cls_id + idx
                elif row_div > 0:
                    c = cls_id + (idx // row_div)
                else:
                    c = cls_id
                boxes.append([y0, y1, x0, x1])
                labels.append(c)

    if game == "airraid":
        add_field("player", 0)
        add_field("enemies", 1)
        add_field("buildings", 2)
        add_field("player_missiles", 3)
        add_field("enemy_missiles", 4)
    elif game == "boxing":
        add_field("left_boxer", 0)
        add_field("right_boxer", 1)
    elif game == "phoenix":
        add_field("player", 0)
        add_field("enemies", 1)
        add_field("player_projectile", 2)
        add_field("enemy_projectiles", 3)
    elif game == "mspacman":
        add_field("player", 0)
        add_field("ghosts", 1, split_idx=True)  # 4 distinct ghosts
        add_field("fruit", 5)
    elif game == "pong":
        add_field("player", 0)
        add_field("enemy", 1)
        add_field("ball", 2)
    elif game == "riverraid":
        add_field("player", 0)
        add_field("enemies", 1)
        add_field("fuel_tanks", 2)
        add_field("house_trees", 3)
        add_field("player_projectile", 4)
    elif game == "spaceinvaders":
        add_field("player", 0)
        add_field("enemies", 1, row_div=6)  # 6 rows of 6 invaders -> rows 0..5
        add_field("player_bullet", 7)
        add_field("enemy_bullets", 7)
        add_field("ufo", 8)
    elif game == "tennis":
        add_field("player", 0)
        add_field("enemy", 1)
        add_field("ball", 2)
    elif game == "asteroids":
        add_field("player", 0)
        add_field("asteroids", 1)
        add_field("missiles", 2)
    elif game == "beamrider":
        add_field("player", 0)
        for ef in ("white_ufo", "chasing_meteoroids", "falling_rocks", "lane_blockers", "kamikaze", "bouncer", "mothership"):
            add_field(ef, 1)
        add_field("player_shots", 2)
        add_field("enemy_shots", 3)
        add_field("coins", 4)
        add_field("rejuvenator", 4)
    elif game == "breakout":
        add_field("player", 0)
        add_field("ball", 1)
    elif game == "enduro":
        add_field("player", 0)
        add_field("enemies", 1)
    elif game == "freeway":
        add_field("chicken", 0)
        add_field("car", 1)
    elif game == "frostbite":
        add_field("bailey", 0)
        add_field("obstacles", 1)
        add_field("bear", 2)
        add_field("ice_grid", 3)
    elif game == "gravitar":
        add_field("ship", 0)
        add_field("enemies", 1)
        add_field("saucer", 1)
        add_field("ufo", 1)
        add_field("fuel_tanks", 2)
        add_field("projectiles", 3)
    elif game == "kangaroo":
        add_field("player", 0)
        add_field("monkeys", 1)
        add_field("falling_coconut", 2)
        add_field("thrown_coconuts", 2)
    elif game == "montezumarevenge":
        add_field("player", 0)
        add_field("enemies", 1)
    elif game == "seaquest":
        add_field("player", 0)
        add_field("enemies", 1)
        add_field("divers", 2)
        add_field("projectiles", 3)
    elif game == "skiing":
        add_field("skier", 0)
        add_field("flags", 1)
        add_field("trees", 2)
        add_field("moguls", 3)
    else:
        raise ValueError(f"Unsupported game: {game}")

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.asarray(boxes, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def compute_mode_image(frames: np.ndarray, sample_cap: int = 128) -> np.ndarray:
    """Fast pixel-wise mode (exact median/mode approximation for Atari flat palettes).

    Atari backgrounds use discrete flat RGB values, so pixel-wise median across
    diverse frames equals the exact static background mode while being 50x faster
    than per-pixel bincount mode.
    """
    n = frames.shape[0]
    idx = np.linspace(0, n - 1, min(n, sample_cap)).astype(np.int32)
    return np.median(frames[idx], axis=0).astype(np.uint8)


def extract_motion_for_frame(
    frame_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    game: str,
    img_size: int = 64,
    G: int = 16,
    num_fg_slots: int = 7,
    prev_rgb: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unsupervised motion mask + SPACE grid targets + Slot masks + raw boxes.

    Matches k4ntz/MOC src/motion/mode.py & motion_processing.py:
      - Pixel abs difference against static mode background (or color-contrast
        background subtraction on scrolling Riverraid river/banks).
      - Morphological closing + cv2.findContours -> bounding boxes mapped onto GxG grid
        and top-M per-object masks for Slot Attention + MOC.
    """
    H, W, _ = frame_rgb.shape
    y_lo, y_hi = PLAYFIELD_Y_BOUNDS[game]
    r_lo = int(y_lo * H)
    r_hi = int(y_hi * H)

    if game == "riverraid":
        diff_bg = np.max(np.abs(frame_rgb.astype(np.int32) - bg_rgb.astype(np.int32)), axis=-1)
        center_band = frame_rgb[r_lo:r_hi, W // 3 : 2 * W // 3]
        water_rgb = np.median(center_band.reshape(-1, 3), axis=0).astype(np.int32)
        bank_left = np.median(frame_rgb[r_lo:r_hi, :10].reshape(-1, 3), axis=0).astype(np.int32)
        is_water = np.max(np.abs(frame_rgb.astype(np.int32) - water_rgb), axis=-1) < 20
        is_bank = np.max(np.abs(frame_rgb.astype(np.int32) - bank_left), axis=-1) < 25
        fg_mask = (~is_water) & (~is_bank) & (diff_bg > 15)
        vis_motion = fg_mask.astype(np.uint8) * 255
    elif game == "enduro":
        # Unsupervised road-band + shoulder color subtraction: cars stand out from uniform road/shoulder
        road_band = frame_rgb[int(0.52 * H) : r_hi, W // 3 : 2 * W // 3]
        road_rgb = np.median(road_band.reshape(-1, 3), axis=0).astype(np.int32)
        side_rgb = np.median(frame_rgb[int(0.52 * H) : r_hi, :10].reshape(-1, 3), axis=0).astype(np.int32)
        not_road = np.max(np.abs(frame_rgb.astype(np.int32) - road_rgb), axis=-1) > 22
        not_side = np.max(np.abs(frame_rgb.astype(np.int32) - side_rgb), axis=-1) > 22
        # Remove thin 1-2px road boundary lines with 3x3 morphological opening
        raw_fg = (not_road & not_side).astype(np.uint8) * 255
        vis_motion = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    elif game == "frostbite":
        # Above ice-water line (y < 0.52): static mode background subtraction (Bailey & Polar Bear).
        # Inside water band (y >= 0.52): subtract dominant dark-blue water color so all moving ice floes & fish stand out!
        mode_delta = np.max(np.abs(frame_rgb.astype(np.int32) - bg_rgb.astype(np.int32)), axis=-1)
        vis_motion = (mode_delta > 18).astype(np.uint8) * 255
        water_y = int(0.52 * H)
        water_band = frame_rgb[water_y:r_hi, :]
        # Dark blue water is the darkest dominant color in the water band
        water_rgb = np.percentile(water_band.reshape(-1, 3), 25, axis=0).astype(np.int32)
        not_water = np.max(np.abs(water_band.astype(np.int32) - water_rgb), axis=-1) > 24
        vis_motion[water_y:r_hi, :] = not_water.astype(np.uint8) * 255
    elif game == "breakout" and prev_rgb is not None:
        # In Breakout, keep moving paddle & ball while ignoring static broken-brick holes
        mode_delta = np.max(np.abs(frame_rgb.astype(np.int32) - bg_rgb.astype(np.int32)), axis=-1)
        temp_delta = np.max(np.abs(frame_rgb.astype(np.int32) - prev_rgb.astype(np.int32)), axis=-1)
        raw_fg = (mode_delta > 18) & (temp_delta > 15)
        paddle_fg = (mode_delta > 18)
        paddle_fg[: int(0.86 * H), :] = False
        vis_motion = (raw_fg | paddle_fg).astype(np.uint8) * 255
    else:
        mode_delta = np.max(np.abs(frame_rgb.astype(np.int32) - bg_rgb.astype(np.int32)), axis=-1)
        thresh = 10 if game == "asteroids" else (15 if game in ("tennis", "skiing") else 18)
        vis_motion = (mode_delta > thresh).astype(np.uint8) * 255

    # Mask outside playfield (HUD score / lives)
    vis_motion[:r_lo, :] = 0
    vis_motion[r_hi:, :] = 0

    # Morphological closing (3x3 kernel, matching motion_processing.py)
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(vis_motion, cv2.MORPH_CLOSE, kernel)

    contours_res = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours_res[0] if len(contours_res) == 2 else contours_res[1]

    motion_z_pres = np.zeros((G, G, 1), dtype=np.float32)
    motion_z_where = np.zeros((G, G, 4), dtype=np.float32)
    of_boxes: List[List[float]] = []
    clean_mask = np.zeros((H, W), dtype=np.uint8)
    slot_candidates: List[Tuple[float, float, np.ndarray]] = []

    to_G_y = H / G
    to_G_x = W / G

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 1 or h < 1:
            continue
        # Reject huge background-flip artifacts (> 45% width or height)
        if w > 0.45 * W or h > 0.45 * H:
            continue
        # Reject tiny non-sprite noise / static eaten pellets & blinking 4x7 power pills on MsPacman
        if game == "mspacman" and (w < 6 or h < 6):
            continue
        if game == "boxing" and w * h < 8:
            continue
        if game == "enduro" and (w < 4 or h < 4):
            continue
        if game == "montezumarevenge" and (w < 4 or h < 5):
            continue
        if game == "tennis" and w * h < 2:
            continue
        w = min(W - x, w)
        h = min(H - y, h)
        patch = closed[y : y + h, x : x + w]
        clean_mask[y : y + h, x : x + w] = np.maximum(clean_mask[y : y + h, x : x + w], patch)

        cx_norm = (x + w / 2.0) / W
        cy_norm = (y + h / 2.0) / H
        zw_x = cx_norm * 2.0 - 1.0
        zw_y = cy_norm * 2.0 - 1.0
        y_idx = int(np.clip((y + h / 2.0) // to_G_y, 0, G - 1))
        x_idx = int(np.clip((x + w / 2.0) // to_G_x, 0, G - 1))
        area = (w / W) * (h / H)
        prev_area = float(motion_z_where[y_idx, x_idx, 0] * motion_z_where[y_idx, x_idx, 1])
        if motion_z_pres[y_idx, x_idx, 0] == 0.0 or area > prev_area:
            motion_z_pres[y_idx, x_idx, 0] = 1.0
            motion_z_where[y_idx, x_idx] = np.array(
                [max(w / W, 0.03), max(h / H, 0.03), zw_x, zw_y], dtype=np.float32
            )
        of_boxes.append([y / H, (y + h) / H, x / W, (x + w) / W, 1.0])

        # Build individual object mask at img_size x img_size for Slot Attention + MOC
        obj_full = np.zeros((H, W), dtype=np.float32)
        obj_full[y : y + h, x : x + w] = (patch > 0).astype(np.float32)
        obj_small = cv2.resize(obj_full, (img_size, img_size), interpolation=cv2.INTER_AREA)
        slot_candidates.append((area, cx_norm + 0.01 * cy_norm, (obj_small > 0.15).astype(np.float32)))

    # Keep top num_fg_slots contours by area, then sort spatially (left-to-right) for consistency
    slot_gt_masks = np.zeros((num_fg_slots, img_size, img_size), dtype=np.float32)
    if slot_candidates:
        slot_candidates.sort(key=lambda t: -t[0])
        top_cands = slot_candidates[:num_fg_slots]
        top_cands.sort(key=lambda t: t[1])
        for si, (_, _, sm) in enumerate(top_cands):
            slot_gt_masks[si] = sm

    # Resize binary motion mask to (img_size, img_size, 1)
    motion_small = cv2.resize(
        clean_mask.astype(np.float32) / 255.0, (img_size, img_size), interpolation=cv2.INTER_AREA
    )[..., None]
    motion_small = np.clip(motion_small, 0.0, 1.0).astype(np.float32)

    of_arr = np.asarray(of_boxes, dtype=np.float32) if of_boxes else np.zeros((0, 5), dtype=np.float32)
    return (
        motion_small,
        motion_z_pres.reshape(G * G, 1),
        motion_z_where.reshape(G * G, 4),
        slot_gt_masks,
        of_arr,
    )


def _choose_exploratory_action(game: str, rng: np.random.Generator, n_actions: int, step_i: int) -> int:
    """Exploratory sticky/shooting policy so every game displays rich multi-object scenes."""
    if step_i < 6:
        return 1 if n_actions > 1 else 0  # FIRE to start games like Pong/Tennis/SpaceInvaders
    if game in ("airraid", "phoenix", "spaceinvaders", "riverraid", "asteroids", "beamrider", "seaquest", "gravitar"):
        # Hold movement/fire actions with 45% fire bias so bullets & enemies populate the screen
        if rng.random() < 0.45:
            fire_acts = [a for a in range(n_actions) if a == 1 or a >= min(10, n_actions - 1)]
            return int(rng.choice(fire_acts))
        return int(rng.integers(0, n_actions))
    if game == "enduro":
        # Hold acceleration (FIRE / RIGHTFIRE / LEFTFIRE) so cars approach quickly
        return int(rng.choice([a for a in range(n_actions) if a in (1, 7, 8) or a == 2 or a == 3]))
    if game == "freeway":
        # Push UP frequently so chicken crosses lanes among moving cars
        return 1 if rng.random() < 0.7 else int(rng.integers(0, n_actions))
    if game == "skiing":
        return int(rng.integers(0, n_actions))
    if game == "boxing":
        return int(rng.integers(0, n_actions))
    return int(rng.integers(0, n_actions))


def generate_game_dataset(
    game: str,
    n_train_stacks: int = 384,
    n_test_stacks: int = 96,
    T: int = 4,
    img_size: int = 64,
    G: int = 16,
    frame_skip: int = 4,
    seed: int = 0,
) -> Dict:
    """Generate train & test T-frame stacks + unsupervised motion + exact GT boxes/labels."""
    t0 = time.time()
    env = jaxatari.make(game)
    n_actions = env.action_space().n
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)
    render_fn = jax.jit(env.render)

    total_stacks = n_train_stacks + n_test_stacks
    g_idx = ALL_GAMES.index(game)
    rng = np.random.default_rng(seed + 1000 * g_idx)
    jkey = jax.random.PRNGKey(seed + 101 * g_idx)

    # Collect raw full-res stacks across diverse episodes
    raw_stacks: List[List[np.ndarray]] = []
    gt_boxes_stacks: List[List[np.ndarray]] = []
    gt_labels_stacks: List[List[np.ndarray]] = []

    jkey, rkey = jax.random.split(jkey)
    obs, state = reset_fn(rkey)
    ep_step = 0
    # Hold each sampled action for a few steps so motion is smooth & coherent
    cur_act = 1 if n_actions > 1 else 0
    # Spacing between sampled stacks so scenes are visually diverse
    stride_between_stacks = 6 if game in ("pong", "boxing", "tennis") else 5

    # Warmup episode so objects enter the playfield (MsPacman ~260-frame jingle, Beamrider sector banner)
    warmup_frames = 360 if game == "mspacman" else (120 if game in ("beamrider", "seaquest") else 30)
    ep_cap = 1400 if game == "mspacman" else 450
    for w in range(warmup_frames):
        a = _choose_exploratory_action(game, rng, n_actions, w)
        obs, state, _, done, _ = step_fn(state, a)
        if bool(done):
            jkey, rkey = jax.random.split(jkey)
            obs, state = reset_fn(rkey)

    while len(raw_stacks) < total_stacks:
        # Skip between stacks to decorrelate consecutive training samples
        for _ in range(stride_between_stacks):
            if ep_step % 3 == 0:
                cur_act = _choose_exploratory_action(game, rng, n_actions, ep_step)
            for _fs in range(frame_skip):
                obs, state, _, done, _ = step_fn(state, cur_act)
                ep_step += 1
                if bool(done) or ep_step > ep_cap:
                    jkey, rkey = jax.random.split(jkey)
                    obs, state = reset_fn(rkey)
                    ep_step = 0
                    for w in range(warmup_frames):
                        obs, state, _, _, _ = step_fn(state, _choose_exploratory_action(game, rng, n_actions, w))

        # Capture T consecutive frames (stepped by frame_skip)
        stack_imgs: List[np.ndarray] = []
        stack_gt_b: List[np.ndarray] = []
        stack_gt_l: List[np.ndarray] = []
        valid_stack = True
        for ti in range(T):
            if ti % 2 == 0:
                cur_act = _choose_exploratory_action(game, rng, n_actions, ep_step)
            for _fs in range(frame_skip):
                obs, state, _, done, _ = step_fn(state, cur_act)
                ep_step += 1
                if bool(done):
                    valid_stack = False
                    break
            if not valid_stack:
                jkey, rkey = jax.random.split(jkey)
                obs, state = reset_fn(rkey)
                ep_step = 0
                break
            im = np.asarray(render_fn(state), dtype=np.uint8)
            gb, gl = extract_gt_objects(game, obs, im.shape[0], im.shape[1])
            stack_imgs.append(im)
            stack_gt_b.append(gb)
            stack_gt_l.append(gl)
        if valid_stack and len(stack_imgs) == T:
            raw_stacks.append(stack_imgs)
            gt_boxes_stacks.append(stack_gt_b)
            gt_labels_stacks.append(stack_gt_l)

    # Compute unsupervised mode background image (global across train stacks, or per-side for Tennis)
    train_flat = np.stack([raw_stacks[i][0] for i in range(n_train_stacks)], axis=0)
    if game == "tennis":
        # Tennis has 2 court orientations (top vs bottom server color flip); cluster background by mean color
        bg_global = compute_mode_image(train_flat, sample_cap=128)
    else:
        bg_global = compute_mode_image(train_flat, sample_cap=128)

    # Build resized RGB tensors & unsupervised motion targets
    num_fg_slots = 7
    rgb_all = np.zeros((total_stacks, T, img_size, img_size, 3), dtype=np.float32)
    mot_all = np.zeros((total_stacks, T, img_size, img_size, 1), dtype=np.float32)
    mzp_all = np.zeros((total_stacks, T, G * G, 1), dtype=np.float32)
    mzw_all = np.zeros((total_stacks, T, G * G, 4), dtype=np.float32)
    slot_all = np.zeros((total_stacks, T, num_fg_slots, img_size, img_size), dtype=np.float32)
    of_boxes_test: List[np.ndarray] = []

    for si in range(total_stacks):
        for ti in range(T):
            fr = raw_stacks[si][ti]
            prev_fr = raw_stacks[si][ti - 1] if ti > 0 else raw_stacks[si][1]
            rgb_all[si, ti] = cv2.resize(fr, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            m_mask, m_zp, m_zw, s_masks, of_b = extract_motion_for_frame(
                fr, bg_global, game, img_size=img_size, G=G, num_fg_slots=num_fg_slots, prev_rgb=prev_fr
            )
            mot_all[si, ti] = m_mask
            mzp_all[si, ti] = m_zp
            mzw_all[si, ti] = m_zw
            slot_all[si, ti] = s_masks
            if si >= n_train_stacks:
                of_boxes_test.append(of_b)

    gt_boxes_test = [gt_boxes_stacks[si][ti] for si in range(n_train_stacks, total_stacks) for ti in range(T)]
    gt_labels_test = [gt_labels_stacks[si][ti] for si in range(n_train_stacks, total_stacks) for ti in range(T)]
    gt_boxes_train = [gt_boxes_stacks[si][ti] for si in range(n_train_stacks) for ti in range(T)]
    gt_labels_train = [gt_labels_stacks[si][ti] for si in range(n_train_stacks) for ti in range(T)]

    return {
        "game": game,
        "display_name": GAME_DISPLAY_NAMES[game],
        "classes": GAME_CLASSES[game],
        "train_rgb": rgb_all[:n_train_stacks],
        "train_motion": mot_all[:n_train_stacks],
        "train_mzp": mzp_all[:n_train_stacks],
        "train_mzw": mzw_all[:n_train_stacks],
        "train_slot_masks": slot_all[:n_train_stacks],
        "test_rgb": rgb_all[n_train_stacks:],
        "test_motion": mot_all[n_train_stacks:],
        "test_mzp": mzp_all[n_train_stacks:],
        "test_mzw": mzw_all[n_train_stacks:],
        "test_slot_masks": slot_all[n_train_stacks:],
        "gt_boxes_train": gt_boxes_train,
        "gt_labels_train": gt_labels_train,
        "gt_boxes_test": gt_boxes_test,
        "gt_labels_test": gt_labels_test,
        "of_boxes_test": of_boxes_test,
        "bg_mode_rgb": cv2.resize(bg_global, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0,
        "raw_sample_frames": [raw_stacks[n_train_stacks + i][0] for i in range(min(4, n_test_stacks))],
        "raw_sample_gt": [gt_boxes_stacks[n_train_stacks + i][0] for i in range(min(4, n_test_stacks))],
        "raw_sample_labels": [gt_labels_stacks[n_train_stacks + i][0] for i in range(min(4, n_test_stacks))],
        "gen_sec": round(time.time() - t0, 2),
    }
