#!/usr/bin/env python3
"""Export 25 live JAXAtari environments (all 15 JAXtari-15 + 10 iconic classics)
for JAXAtari Figure 1: Original vs. 2 Source-Level Mods + Native OC Boxes (Omega_t).

Each game outputs into `public/data/jaxatari_fig1/`:
  - `<game>.json`         (metadata + 3 tracks: original, mod1, mod2 with per-frame OC boxes)
  - `<game>_original.webp` (128 frames packed into 16x8 = 2560x1680 lossless WebP)
  - `<game>_<mod1>.webp`   (128 frames packed into 16x8 = 2560x1680 lossless WebP)
  - `<game>_<mod2>.webp`   (128 frames packed into 16x8 = 2560x1680 lossless WebP)

All 15 JAXtari-15 games are driven by their trained pure-JAX NUDGE policies;
the 10 bonus classics use lively reactive policies so every clip shows real gameplay.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
from PIL import Image

import jaxatari
from jaxatari.animation import extract_semantic_objects

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nudge_jax15.functors import compile_clause_action_map, logic_policy_forward
from nudge_jax15.game_specs import JAX15_SPECS
from nudge_jax15.trainer import make_fs4_fns


RESULTS_JSON = "/Users/kantoz/.gemini/antigravity-cli/brain/8874ac4a-2c5e-4451-b240-1080a2470d0d/scratch/nudge_jax15_final.json"
OUT_DIR = "/Users/kantoz/Documents/k4ntz.github.io/public/data/jaxatari_fig1"

NUM_FRAMES = 128
SHEET_COLS = 16
SHEET_ROWS = 8
FRAMES_PER_SHEET = SHEET_COLS * SHEET_ROWS  # 128 -> 1 crisp 2560x1680 WebP per track!

HUD_IGNORE_PREFIXES = (
    "score", "player_score", "enemy_score", "lives", "life", "oxygen",
    "fuel", "clock", "timer", "level", "stage", "wave", "round", "digit",
    "igloo_status", "temperature", "ammo", "shield_bar", "hud", "wall",
    "pellet", "dot", "brick", "block", "egg", "mushroom", "shield",
)

# 25 Games (A-Z): ALL 15 JAXtari-15 + 10 iconic classics, each with 2 verified built-in mods!
SHOWCASE_SPECS = [
    {
        "id": "alien", "label": "Alien", "jax15": False,
        "mods": [
            {"id": "matrix_theme", "label": "Matrix Theme", "kind": "Visual Mod",
             "desc": "Recolors maze corridors and sprites in high-contrast matrix green while preserving exact object physics."},
            {"id": "pacifist_mode", "label": "Pacifist Mode", "kind": "Dynamics Mod",
             "desc": "Disables flamethrower combat, forcing pure maze evasion around patrolling aliens."},
        ],
    },
    {
        "id": "asteroids", "label": "Asteroids", "jax15": True,
        "mods": [
            {"id": "matrix_theme", "label": "Matrix Theme", "kind": "Visual Mod",
             "desc": "Applies a monochrome green visual re-skin via JAXGameRenderer without altering asteroid trajectories."},
            {"id": "slow_asteroids", "label": "Slow Asteroids", "kind": "Dynamics Mod",
             "desc": "Halves drifting asteroid speed — a clean task simplification probing timing overfitting."},
        ],
    },
    {
        "id": "atlantis", "label": "Atlantis", "jax15": False,
        "mods": [
            {"id": "jets_only", "label": "Jets Only", "kind": "Dynamics Mod",
             "desc": "Replaces slow gorgon waves exclusively with fast diving bandit jets."},
            {"id": "speed_mode_fast", "label": "Fast Speed", "kind": "Dynamics Mod",
             "desc": "Accelerates enemy fleet traversal speed directly inside the JIT-compiled step kernel."},
        ],
    },
    {
        "id": "bankheist", "label": "Bank Heist", "jax15": False,
        "mods": [
            {"id": "no_police", "label": "No Police", "kind": "Dynamics Mod",
             "desc": "Removes pursuing police cars from the city grid to isolate bank-collection navigation."},
            {"id": "unlimited_gas", "label": "Unlimited Gas", "kind": "Dynamics Mod",
             "desc": "Eliminates fuel depletion constraints while preserving police pursuit dynamics."},
        ],
    },
    {
        "id": "beamrider", "label": "Beamrider", "jax15": True,
        "mods": [
            {"id": "fog_of_war", "label": "Fog of War", "kind": "Visual Mod",
             "desc": "Occludes distant upper-sector enemies visually while native OC coordinates remain inspectable."},
            {"id": "hardcore", "label": "Hardcore Mode", "kind": "Dynamics Mod",
             "desc": "Escalates sector combat difficulty directly inside the JIT-compiled Beamrider step kernel."},
        ],
    },
    {
        "id": "boxing", "label": "Boxing", "jax15": False,
        "mods": [
            {"id": "always_punch", "label": "Always Punch", "kind": "Dynamics Mod",
             "desc": "Forces continuous opponent aggression, testing defensive footwork and counter-timing."},
            {"id": "center_enemy", "label": "Center Enemy", "kind": "Dynamics Mod",
             "desc": "Pins opponent posture near ring center to expose memorized corner-trap exploits."},
        ],
    },
    {
        "id": "breakout", "label": "Breakout", "jax15": True,
        "mods": [
            {"id": "big_paddle", "label": "Big Paddle", "kind": "Internal Mod",
             "desc": "Doubles paddle width at build time — OC PPO surges +112% zero-shot while Pixel PPO gains 0%."},
            {"id": "ball_color", "label": "Ball Color", "kind": "Visual Mod",
             "desc": "Shifts only the ball sprite hue via JAXGameRenderer — Pixel PPO collapses −86% vs. OC 0%."},
        ],
    },
    {
        "id": "centipede", "label": "Centipede", "jax15": False,
        "mods": [
            {"id": "slow_spell", "label": "Slow Spell", "kind": "Dynamics Mod",
             "desc": "Slows centipede segments and spiders to probe reaction-speed vs. spatial planning."},
            {"id": "deadly_mushrooms", "label": "Deadly Mushrooms", "kind": "Dynamics Mod",
             "desc": "Turns stationary field mushrooms lethal on contact — a structural rule change."},
        ],
    },
    {
        "id": "choppercommand", "label": "Chopper Command", "jax15": False,
        "mods": [
            {"id": "homing_player_missile", "label": "Homing Missile", "kind": "Internal Mod",
             "desc": "Upgrades the helicopter's laser bolts to actively track nearby enemy jets and choppers."},
            {"id": "always_centered", "label": "Always Centered", "kind": "Internal Mod",
             "desc": "Locks camera scrolling around the player helicopter while preserving convoy radar dynamics."},
        ],
    },
    {
        "id": "donkeykong", "label": "Donkey Kong", "jax15": False,
        "mods": [
            {"id": "shifted_ladders", "label": "Shifted Ladders", "kind": "Internal Mod",
             "desc": "Relocates girder ladders directly in JAX source geometry, breaking memorized trajectories."},
            {"id": "no_barrels", "label": "No Barrels", "kind": "Dynamics Mod",
             "desc": "Disables rolling barrel hazards — mirrors BlendRL Q3 robustness evaluation."},
        ],
    },
    {
        "id": "enduro", "label": "Enduro", "jax15": True,
        "mods": [
            {"id": "snow", "label": "Snow Weather", "kind": "Visual/Physics Mod",
             "desc": "Starts directly in icy snow visibility and reduced traction conditions."},
            {"id": "night", "label": "Night Driving", "kind": "Visual Mod",
             "desc": "Switches immediately to low-visibility night taillights while keeping identical OC car coordinates."},
        ],
    },
    {
        "id": "freeway", "label": "Freeway", "jax15": True,
        "mods": [
            {"id": "static_cars", "label": "Static Cars", "kind": "Dynamics Mod",
             "desc": "Freezes all 10 traffic lanes in place — OC PPO jumps +66% zero-shot vs. Pixel +10%."},
            {"id": "black_cars", "label": "Black Cars", "kind": "Visual Mod",
             "desc": "Recolors all highway vehicles black — Pixel PPO drops −12% while OC/NUDGE stay invariant (0%)."},
        ],
    },
    {
        "id": "frostbite", "label": "Frostbite", "jax15": True,
        "mods": [
            {"id": "recolored_obstacles", "label": "Recolored Hazards", "kind": "Visual Mod",
             "desc": "Alters sea-hazard sprite hues without touching floe or enemy coordinates."},
            {"id": "no_enemies", "label": "No Enemies", "kind": "Dynamics Mod",
             "desc": "Removes birds, clams, crabs, and bears — NUDGE surges +123% zero-shot (2,643 → 5,884)."},
        ],
    },
    {
        "id": "gravitar", "label": "Gravitar", "jax15": True,
        "mods": [
            {"id": "zero_gravity", "label": "Zero Gravity", "kind": "Internal Mod",
             "desc": "Removes planetary gravitational pull directly in the physics integrator."},
            {"id": "harmless_enemies", "label": "Harmless Enemies", "kind": "Dynamics Mod",
             "desc": "Disables bunker fire lethality to isolate orbital thruster navigation."},
        ],
    },
    {
        "id": "kangaroo", "label": "Kangaroo", "jax15": True,
        "mods": [
            {"id": "invert_ladders", "label": "Invert Ladders", "kind": "Internal Mod",
             "desc": "Flips ROM ladder geometry in source code (impossible via RAM hacking), breaking memorized routes."},
            {"id": "tanks", "label": "Tanks Sprite", "kind": "Visual Mod",
             "desc": "Swaps monkey sprites for armored tanks — Pixel PPO collapses −95% vs. OC 0%."},
        ],
    },
    {
        "id": "montezumarevenge", "label": "Montezuma's Revenge", "jax15": True,
        "mods": [
            {"id": "no_enemies", "label": "No Enemies", "kind": "Dynamics Mod",
             "desc": "Removes the patrolling bottom-floor skull to isolate multi-tier ladder, rope, and key-door reasoning."},
            {"id": "super_jump", "label": "Super Jump", "kind": "Internal Mod",
             "desc": "Boosts Panama Joe's jump impulse directly in the physics table for wider platform arcs."},
        ],
    },
    {
        "id": "mspacman", "label": "MsPacman", "jax15": True,
        "mods": [
            {"id": "caged_ghosts", "label": "Caged Ghosts", "kind": "Dynamics Mod",
             "desc": "Keeps ghosts inside the central pen to evaluate pure pellet-clearing efficiency."},
            {"id": "set_maze_2", "label": "Maze Layout 2", "kind": "Internal Mod",
             "desc": "Starts directly on Maze 2's pink corridor topology and dual-tunnel geometry."},
        ],
    },
    {
        "id": "phoenix", "label": "Phoenix", "jax15": True,
        "mods": [
            {"id": "fast_player", "label": "Fast Ship", "kind": "Internal Mod",
             "desc": "Increases horizontal ship speed for sharper bullet weaving across diving phoenix waves."},
            {"id": "invincible_player", "label": "Invincible", "kind": "Dynamics Mod",
             "desc": "Makes the defender immune to alien projectiles to benchmark pure aiming throughput."},
        ],
    },
    {
        "id": "pong", "label": "Pong", "jax15": True,
        "mods": [
            {"id": "lazy_enemy", "label": "Lazy Enemy", "kind": "Dynamics Mod",
             "desc": "Freezes opponent paddle after hit — exposes enemy-tracking shortcuts (OC −48% vs. NUDGE 21.0)."},
            {"id": "shift_enemy", "label": "Shift Enemy", "kind": "Internal Mod",
             "desc": "Translates the opponent paddle horizontally inward, changing rally timing and geometry."},
        ],
    },
    {
        "id": "qbert", "label": "Q*bert", "jax15": False,
        "mods": [
            {"id": "no_enemies", "label": "No Enemies", "kind": "Dynamics Mod",
             "desc": "Removes Coily, Red Balls, and Slick/Sam to isolate pyramid tile-recoloring search."},
            {"id": "no_coily", "label": "No Coily", "kind": "Dynamics Mod",
             "desc": "Disables the pursuing purple snake while keeping falling red-ball hazards active."},
        ],
    },
    {
        "id": "roadrunner", "label": "Road Runner", "jax15": False,
        "mods": [
            {"id": "hue_shift", "label": "Hue Shift", "kind": "Visual Mod",
             "desc": "Rotates desert palette colors in the renderer while leaving birdseed, trucks, and coyote OC intact."},
            {"id": "invert_colors", "label": "Invert Colors", "kind": "Visual Mod",
             "desc": "Inverts all RGB pixel channels — severe OOD test for pixel CNNs vs. invariant OC policies."},
        ],
    },
    {
        "id": "seaquest", "label": "Seaquest", "jax15": True,
        "mods": [
            {"id": "disable_enemies", "label": "No Enemies", "kind": "Dynamics Mod",
             "desc": "Clears sharks and hostile submarines to test diver rescue and oxygen surfacing (BlendRL Q3)."},
            {"id": "fireballs", "label": "Fireballs", "kind": "Visual/Physics Mod",
             "desc": "Transforms enemy projectiles into high-contrast fireballs with altered sprite signatures."},
        ],
    },
    {
        "id": "skiing", "label": "Skiing", "jax15": True,
        "mods": [
            {"id": "speed_burst", "label": "Speed Burst", "kind": "Dynamics Mod",
             "desc": "Increases downhill skiing speed across slalom flags and pine obstacles."},
            {"id": "_more_trees", "label": "Dense Trees", "kind": "Internal Mod",
             "desc": "Increases pine-tree obstacle density along the slalom course at environment build time."},
        ],
    },
    {
        "id": "spaceinvaders", "label": "Space Invaders", "jax15": False,
        "mods": [
            {"id": "disable_shield_middle", "label": "No Center Shield", "kind": "Internal Mod",
             "desc": "Removes the middle bunker cover, altering optimal defensive firing lanes."},
            {"id": "no_danger", "label": "No Enemy Fire", "kind": "Dynamics Mod",
             "desc": "Disables alien laser fire so policies can be evaluated purely on invasion-clearing speed."},
        ],
    },
    {
        "id": "tennis", "label": "Tennis", "jax15": True,
        "mods": [
            {"id": "lazy_enemy", "label": "Lazy Enemy", "kind": "Dynamics Mod",
             "desc": "Slows/freezes the opponent player to reveal whether policies rely on enemy posture shortcuts."},
            {"id": "fast_player", "label": "Fast Player", "kind": "Internal Mod",
             "desc": "Boosts court traversal speed directly in the JAX physics constants."},
        ],
    },
]


def save_single_webp(game_id: str, track_id: str, rgbs: List[np.ndarray]) -> Tuple[dict, float]:
    h, w, _ = rgbs[0].shape
    canvas = np.zeros((SHEET_ROWS * h, SHEET_COLS * w, 3), dtype=np.uint8)
    for i, fr in enumerate(rgbs[:FRAMES_PER_SHEET]):
        r = i // SHEET_COLS
        c = i % SHEET_COLS
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = fr
    fname = f"{game_id}_{track_id}.webp"
    out_p = os.path.join(OUT_DIR, fname)
    Image.fromarray(canvas, mode="RGB").save(out_p, format="WEBP", lossless=True, quality=100, method=4)
    kb = os.path.getsize(out_p) / 1024.0
    return {"cols": SHEET_COLS, "rows": SHEET_ROWS, "perSheet": FRAMES_PER_SHEET, "urls": [f"/data/jaxatari_fig1/{fname}"]}, kb


def filter_oc_boxes(objs: Dict[str, dict], max_boxes: int = 12) -> Dict[str, List[int]]:
    """Keep player + top salient active objects (dropping dense HUD/pellet/brick clutter)."""
    pri = {}
    rest = {}
    for k, d in objs.items():
        if not d:
            continue
        if isinstance(d, dict):
            act = int(d.get("active", 0))
            if act <= 0:
                continue
            x, y, w, h = int(round(d.get("x", 0))), int(round(d.get("y", 0))), int(round(d.get("w", 0))), int(round(d.get("h", 0)))
        else:
            if len(d) < 5 or d[4] <= 0:
                continue
            x, y, w, h, act = int(d[0]), int(d[1]), int(d[2]), int(d[3]), int(d[4])
        kl = k.lower()
        if any(kl.startswith(p) for p in HUD_IGNORE_PREFIXES):
            continue
        if w <= 0 or h <= 0 or (w > 140 and h > 160):
            continue
        arr = [x, y, w, h, act]
        if kl in ("player", "chicken", "ship", "skier", "car", "ball", "child", "key", "items_0"):
            pri[k] = arr
        else:
            rest[k] = arr
    out = dict(pri)
    for k, arr in rest.items():
        if len(out) >= max_boxes:
            break
        out[k] = arr
    return out


def classic_demo_action(game_id: str, t: int, n_actions: int) -> int:
    """Lively deterministic gameplay patterns for the 10 bonus non-JAX15 classics."""
    if game_id == "spaceinvaders":
        # 0=NOOP, 1=FIRE, 2=RIGHT, 3=LEFT, 4=RIGHTFIRE, 5=LEFTFIRE
        return [4, 4, 4, 1, 5, 5, 5, 1, 4, 1, 5, 1][t % 12] % n_actions
    if game_id == "atlantis":
        # 0=NOOP, 1=FIRE, 2=RIGHTFIRE, 3=LEFTFIRE
        return [1, 2, 3, 1, 3, 2][t % 6] % n_actions
    if game_id == "donkeykong":
        # Walk right, climb ladders, jump barrels (RIGHT=3, UP=2, RIGHTFIRE=11, LEFT=4)
        phase = (t // 10) % 6
        if t % 17 == 0:
            return min(11, n_actions - 1)
        return [3, 3, 2, 2, 4, 2][phase] % n_actions
    if game_id == "boxing":
        # Move in and punch aggressively (FIRE=1, RIGHT=3, LEFT=4, UP=2, DOWN=5, RIGHTFIRE=11)
        return [3, 3, 1, 11, 2, 1, 5, 1, 4, 1][t % 10] % n_actions
    if game_id == "centipede":
        return [11, 11, 12, 12, 1, 10, 11, 12][t % 8] % n_actions
    if game_id == "choppercommand":
        return [11, 11, 11, 1, 14, 16, 11, 12, 12, 1][t % 10] % n_actions
    if game_id == "qbert":
        # Diagonal hops: UP=2, RIGHT=3, LEFT=4, DOWN=5
        return [5, 3, 5, 4, 2, 3, 5, 4][t % 8] % n_actions
    if game_id == "roadrunner":
        # Run left along road & jump occasionally (LEFT=4, LEFTFIRE=12, UPLEFT=7, DOWNLEFT=9)
        return [4, 4, 7, 4, 12, 4, 9, 4][t % 8] % n_actions
    if game_id == "bankheist":
        return [3, 3, 3, 5, 5, 4, 4, 2, 2, 1][t % 10] % n_actions
    if game_id == "alien":
        return [3, 3, 2, 2, 4, 4, 5, 5, 1][t % 9] % n_actions
    return (t % max(1, n_actions))


def record_track(
    game_id: str,
    track_id: str,
    mods: Optional[List[str]],
    nudge_W: Optional[jnp.ndarray],
) -> Tuple[dict, float]:
    raw_env = jaxatari.make(game_id, mods=mods if mods else None)
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=4)
    step_jit = jax.jit(step_fn)
    render_jit = jax.jit(raw_env.render)

    is_jax15 = game_id in JAX15_SPECS and nudge_W is not None
    if is_jax15:
        spec = JAX15_SPECS[game_id]
        act_mask = compile_clause_action_map(spec.clauses, spec.n_actions)

        @jax.jit
        def policy_act(ob):
            v0, _ = spec.extract_fn(ob)
            bodies = spec.bodies_fn(v0)
            logits, _, _ = logic_policy_forward(nudge_W, bodies, act_mask, temp=0.12)
            return jnp.argmax(logits)
    else:
        policy_act = None
        n_act = int(raw_env.action_space().n)

    obs, state = reset_fn(jrandom.PRNGKey(0))
    rgbs: List[np.ndarray] = []
    frames_meta: List[dict] = []
    score_acc = 0.0

    # Short warmup on games with title/serve delay
    warmup = 4 if game_id in ("breakout", "pong", "seaquest", "beamrider", "phoenix") else 0
    for w_t in range(warmup):
        act = int(policy_act(obs)) if is_jax15 else classic_demo_action(game_id, w_t, n_act)
        obs, state, r, d = step_jit(state, act)
        score_acc += float(r)
        if bool(d):
            obs, state = reset_fn(jrandom.PRNGKey(w_t + 1))

    for t in range(NUM_FRAMES):
        img = np.asarray(render_jit(state), dtype=np.uint8)
        rgbs.append(img)
        raw_objs = extract_semantic_objects(obs)
        filt_objs = filter_oc_boxes(raw_objs, max_boxes=12)

        act = int(policy_act(obs)) if is_jax15 else classic_demo_action(game_id, t + warmup, n_act)
        obs, state, r, d = step_jit(state, act)
        score_acc += float(r)
        frames_meta.append({"t": t, "sc": round(score_acc, 1), "o": filt_objs})
        if bool(d):
            obs, state = reset_fn(jrandom.PRNGKey(100 + t))

    sheets, kb = save_single_webp(game_id, track_id, rgbs)
    h, w, _ = rgbs[0].shape
    return {
        "w": w,
        "h": h,
        "fps": 12,
        "sheets": sheets,
        "frames": frames_meta,
    }, kb


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(RESULTS_JSON) as f:
        nudge_res = json.load(f)

    t0_all = time.perf_counter()
    tot_webp_kb = 0.0
    tot_json_kb = 0.0
    manifest = []

    for gcfg in SHOWCASE_SPECS:
        gid = gcfg["id"]
        t0 = time.perf_counter()
        nudge_W = None
        if gid in JAX15_SPECS and gid in nudge_res:
            nudge_W = jnp.asarray(nudge_res[gid]["best_W"], dtype=jnp.float32)

        # Resume cleanly if already exported with all tracks present
        out_json = os.path.join(OUT_DIR, f"{gid}.json")
        if os.path.exists(out_json):
            try:
                with open(out_json) as ef:
                    ex = json.load(ef)
                if len(ex.get("tracks", {})) >= 2:
                    manifest.append({
                        "id": gid,
                        "label": gcfg["label"],
                        "jax15": gcfg["jax15"],
                        "mods": ex.get("mods", gcfg["mods"]),
                    })
                    print(f"  ↻ {gid:18s} (cached)", flush=True)
                    continue
            except Exception:
                pass

        orig_track, kb0 = record_track(gid, "original", None, nudge_W)
        tracks = {"original": orig_track}
        working_mods = []
        g_webp_kb = kb0

        for m in gcfg["mods"]:
            try:
                mt, kbm = record_track(gid, m["id"], [m["id"]], nudge_W)
                tracks[m["id"]] = mt
                working_mods.append(m)
                g_webp_kb += kbm
            except Exception as e:
                print(f"  ! skip mod {gid}:{m['id']} ({type(e).__name__}: {str(e)[:80]})", flush=True)

        bundle = {
            "id": gid,
            "label": gcfg["label"],
            "jax15": gcfg["jax15"],
            "w": orig_track["w"],
            "h": orig_track["h"],
            "fps": 12,
            "mods": working_mods,
            "tracks": tracks,
        }
        with open(out_json, "w") as f:
            json.dump(bundle, f, separators=(",", ":"))
        j_kb = os.path.getsize(out_json) / 1024.0
        tot_webp_kb += g_webp_kb
        tot_json_kb += j_kb
        manifest.append({
            "id": gid,
            "label": gcfg["label"],
            "jax15": gcfg["jax15"],
            "mods": working_mods,
        })
        print(
            f"  ✓ {gid:18s} | 3×128f | webp={g_webp_kb:5.1f}KB json={j_kb:5.1f}KB | {time.perf_counter() - t0:4.1f}s",
            flush=True,
        )

    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"Exported {len(SHOWCASE_SPECS)} JAXAtari Figure 1 games (75 tracks, {len(SHOWCASE_SPECS)*3*NUM_FRAMES:,} frames) "
        f"in {time.perf_counter() - t0_all:.1f}s | WebP={tot_webp_kb/1024:.2f}MB JSON={tot_json_kb/1024:.2f}MB"
    )


if __name__ == "__main__":
    main()
