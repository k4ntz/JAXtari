#!/usr/bin/env python3
"""Export real live JAXAtari scene bundles for the JAXAtari and NUDGE blog posts:

1. `public/data/jaxatari_showcase_scenes.json`:
   Real JAXAtari Base vs. Mod rollouts across 3 representative games:
     - Kangaroo : original | invert_ladders | tanks
     - Breakout : original | big_paddle     | ball_color
     - Freeway  : original | static_cars    | black_cars
   Each track shares its game's deduplicated SVG sprite atlas and exports live
   native Object-Centric bounding boxes (`o`) alongside pixel sprite layers (`d`).

2. `public/data/nudge_atari_scenes.json`:
   Real JAXAtari rollouts for the two Atari games in NUDGE Table 1 (Freeway & Asterix),
   controlled directly by a pure-JAX Differentiable First-Order Logic Policy
   (NUDGE Eq. 1-8: relational valuation v^(0) -> weighted clause soft-AND/soft-OR ->
   action distribution), with exact per-frame input-atom gradient attributions
   `dv_A / dv^(0)` computed via `jax.grad`!
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

import jaxatari
from jaxatari.animation import (
    HybridSceneRecorder,
    SpriteAtlas,
    extract_semantic_objects,
    unwrap_base_state,
)
from jaxatari.animation.scobots_rewards import _select_active_kangaroo_ladder


# ============================================================================
# PART 1 — JAXAtari Showcase Bundle (Base vs. Semantic / Visual Mods)
# ============================================================================
def _kangaroo_showcase_action(obs) -> int:
    """Clean ladder-climbing & monkey-punching policy for Kangaroo showcase."""
    px = float(obs.player.x) + 0.5 * float(obs.player.width)
    py = float(obs.player.y)
    lx, _ = _select_active_kangaroo_ladder(obs)
    dx = float(lx) - px
    # Check same-floor monkey
    monk_abs = 999.0
    for i in range(len(obs.monkeys.x)):
        if int(obs.monkeys.active[i]) == 1:
            mx = float(obs.monkeys.x[i]) + 0.5 * float(obs.monkeys.width[i])
            my = float(obs.monkeys.y[i]) + 0.5 * float(obs.monkeys.height[i])
            if abs(my - (py + 12.0)) < 18.0:
                monk_abs = min(monk_abs, abs(mx - px))
    if monk_abs <= 16.0:
        return 1  # FIRE
    if abs(dx) <= 3.5:
        return 2  # UP
    return 3 if dx > 0 else 4  # RIGHT / LEFT


def _breakout_showcase_action(obs, t: int) -> int:
    """Clean ball-tracking paddle policy for Breakout showcase."""
    # Actions: 0=NOOP, 1=FIRE, 2=RIGHT, 3=LEFT
    if t < 4 or float(obs.ball.y) <= 0.0 or int(obs.ball.active) == 0:
        return 1  # FIRE to launch ball
    px = float(obs.player.x) + 0.5 * float(obs.player.width)
    bx = float(obs.ball.x) + 0.5 * float(obs.ball.width)
    dx = bx - px
    if dx > 2.5:
        return 2  # RIGHT
    if dx < -2.5:
        return 3  # LEFT
    return 0


def _freeway_showcase_action(obs) -> int:
    """Clean car-dodging policy for Freeway showcase (0=NOOP, 1=UP, 2=DOWN)."""
    cy = float(obs.chicken.y) + 0.5 * float(obs.chicken.height)
    cx = float(obs.chicken.x) + 0.5 * float(obs.chicken.width)
    # Check cars only in the single lane immediately above chicken (lane spacing = 16px)
    for i in range(len(obs.car.x)):
        car_y = float(obs.car.y[i]) + 0.5 * float(obs.car.height[i])
        car_x = float(obs.car.x[i]) + 0.5 * float(obs.car.width[i])
        dy = cy - car_y
        if 4.0 <= dy <= 19.0:
            moving_right = car_y >= 100.0
            dx_approach = (cx - car_x) if moving_right else (car_x - cx)
            # Tight danger envelope (wider only for fast middle lanes 4 & 5)
            max_lead = 22.0 if i in (4, 5) else 13.0
            if -5.0 <= dx_approach <= max_lead:
                return 0  # WAIT for approaching car to pass
    return 1  # UP


def record_jaxatari_mod_track(
    game: str,
    mods: List[str],
    num_frames: int = 64,
    frame_skip: int = 4,
    warmup: int = 0,
    seed: int = 0,
    atlas: SpriteAtlas | None = None,
) -> Tuple[dict, SpriteAtlas]:
    env = jaxatari.make(game, mods=mods if mods else None)
    rec = HybridSceneRecorder(env, atlas=atlas)
    j_reset = jax.jit(env.reset)
    j_step = jax.jit(env.step)

    obs, st = j_reset(jrandom.PRNGKey(seed))
    frames = []
    score_start = None
    score_end = 0
    total_steps = warmup + num_frames

    for t in range(total_steps):
        raw_st = unwrap_base_state(st)
        raw_obs = env._get_observation(raw_st)
        if game == "kangaroo":
            act = _kangaroo_showcase_action(raw_obs)
            act_lbl = {0: "NOOP", 1: "FIRE", 2: "UP", 3: "RIGHT", 4: "LEFT", 5: "DOWN"}.get(act, str(act))
            sc = int(getattr(raw_st, "score", 0))
        elif game == "breakout":
            act = _breakout_showcase_action(raw_obs, t)
            act_lbl = {0: "NOOP", 1: "FIRE", 2: "RIGHT", 3: "LEFT"}.get(act, str(act))
            sc = int(getattr(raw_st, "score", 0))
        else:  # freeway
            act = _freeway_showcase_action(raw_obs)
            act_lbl = {0: "WAIT", 1: "UP", 2: "DOWN"}.get(act, str(act))
            sc = int(getattr(raw_st, "score", 0))

        if t >= warmup:
            if score_start is None:
                score_start = sc
            score_end = sc
            fr = rec.capture_frame(
                raw_st,
                obs=raw_obs,
                extra={"a": act, "al": act_lbl, "sc": sc},
            )
            # Keep only the most informative semantic boxes in `o` for Breakout (avoid 108 static brick boxes bloating JSON!)
            if game == "breakout":
                fr["o"] = {k: v for k, v in fr["o"].items() if k in ("player", "ball")}
            elif game == "kangaroo":
                fr["o"] = {
                    k: v
                    for k, v in fr["o"].items()
                    if (
                        k in ("player", "child", "falling_coconut")
                        or k.startswith("ladders_")
                        or k.startswith("monkeys_")
                        or k.startswith("fruits_")
                    )
                    and v[4] == 1
                }
            frames.append(fr)

        for _ in range(frame_skip):
            obs, st, _, done, _ = j_step(st, jnp.int32(act))
            if bool(done):
                obs, st = j_reset(jrandom.PRNGKey(seed + t + 1))
                break

    return {
        "frames": frames,
        "summary": {"mods": mods, "score_delta": int(score_end - (score_start or 0))},
    }, rec.atlas


def build_jaxatari_showcase(out_path: str):
    print("=== [1/2] Exporting JAXAtari Showcase Bundle ===", flush=True)
    games_spec = {
        "kangaroo": {
            "fps": 12,
            "variants": [
                ("original", [], 64, 14, 0),
                ("invert_ladders", ["invert_ladders"], 64, 14, 0),
                ("tanks", ["tanks"], 64, 14, 0),
            ],
        },
        "breakout": {
            "fps": 14,
            "variants": [
                ("original", [], 64, 3, 6),
                ("big_paddle", ["big_paddle"], 64, 3, 6),
                ("ball_color", ["ball_color"], 64, 3, 6),
            ],
        },
        "freeway": {
            "fps": 12,
            "variants": [
                ("original", [], 68, 4, 4),
                ("static_cars", ["static_cars"], 68, 4, 4),
                ("black_cars", ["black_cars"], 68, 4, 4),
            ],
        },
    }

    games_out = {}
    for gname, cfg in games_spec.items():
        atlas = None
        tracks = {}
        for vid, mods, nf, fs, warm in cfg["variants"]:
            tr, atlas = record_jaxatari_mod_track(
                gname, mods, num_frames=nf, frame_skip=fs, warmup=warm, seed=0, atlas=atlas
            )
            tracks[vid] = tr
            print(f"  [JAXAtari] {gname}/{vid}: {len(tr['frames'])} frames, atlas_sprites={len(atlas.sprites)}, summary={tr['summary']}", flush=True)
        games_out[gname] = {
            "game": gname,
            "w": 160,
            "h": 210,
            "fps": cfg["fps"],
            "atlas": atlas.to_dict(),
            "tracks": tracks,
        }

    bundle = {"v": 1, "fps": 12, "games": games_out}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    raw = json.dumps(bundle, separators=(",", ":"))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(raw)
    print(f"Saved JAXAtari showcase bundle ({len(raw)/1024:.1f} KB) -> {out_path}", flush=True)


# ============================================================================
# PART 2 — NUDGE Differentiable First-Order Logic Bundle (Freeway & Asterix)
# Exact Eq. (1)-(8) tensor forward reasoning + `jax.grad` input-atom explanations!
# ============================================================================
def _softor(xs: jnp.ndarray, gamma: float = 0.08) -> jnp.ndarray:
    """NUDGE Eq. (4) smooth logical OR (log-sum-exp approximation of max)."""
    m = jnp.max(xs)
    return jnp.clip(m + gamma * jnp.log(jnp.sum(jnp.exp((xs - m) / gamma)) + 1e-8), 0.0, 1.0)


# --- Freeway NUDGE Differentiable Logic Policy ---
FREEWAY_ATOMS = [
    "safe_above(P, C)",
    "car_incoming_above(P, C)",
    "car_same_lane(P, C)",
    "near_top_goal(P)",
    "in_traffic_zone(P)",
]
FREEWAY_RULES = [
    {"id": "r0", "w": 0.88, "act": 1, "act_name": "UP", "head": "up_cross(P)", "body": ["safe_above(P, C)", "in_traffic_zone(P)"], "text": "0.88: up_cross(P) :- safe_above(P, C), in_traffic_zone(P)."},
    {"id": "r1", "w": 0.94, "act": 1, "act_name": "UP", "head": "up_sprint(P)", "body": ["safe_above(P, C)", "near_top_goal(P)"], "text": "0.94: up_sprint(P) :- safe_above(P, C), near_top_goal(P)."},
    {"id": "r2", "w": 0.91, "act": 0, "act_name": "NOOP", "head": "wait_car(P)", "body": ["car_incoming_above(P, C)"], "text": "0.91: wait_car(P) :- car_incoming_above(P, C)."},
    {"id": "r3", "w": 0.72, "act": 2, "act_name": "DOWN", "head": "dodge_back(P)", "body": ["car_same_lane(P, C)"], "text": "0.72: dodge_back(P) :- car_same_lane(P, C)."},
]


def _freeway_nudge_forward(v0: jnp.ndarray) -> jnp.ndarray:
    """Map initial relational valuation v0 (5,) -> action atom valuations v_A (3,) [NOOP, UP, DOWN]."""
    safe_abv, car_inc, car_same, near_top, in_traf = v0[0], v0[1], v0[2], v0[3], v0[4]
    # Rule bodies (product t-norm = differentiable logical AND, NUDGE Eq. 3)
    c0 = 0.88 * (safe_abv * in_traf)
    c1 = 0.94 * (safe_abv * near_top)
    c2 = 0.91 * car_inc
    c3 = 0.72 * car_same
    # Combine rules per action via smooth softor (NUDGE Eq. 5-7)
    v_noop = c2
    v_up = _softor(jnp.array([c0, c1]), gamma=0.06)
    v_down = c3
    return jnp.array([v_noop, v_up, v_down], dtype=jnp.float32)


_freeway_jac_fn = jax.jit(jax.jacrev(_freeway_nudge_forward))


def _extract_freeway_valuation(obs) -> Tuple[np.ndarray, str, float]:
    cy = float(obs.chicken.y) + 0.5 * float(obs.chicken.height)
    cx = float(obs.chicken.x) + 0.5 * float(obs.chicken.width)

    max_inc = 0.0
    max_same = 0.0
    threat_car = "car_0"
    best_threat = -1.0

    for i in range(len(obs.car.x)):
        car_y = float(obs.car.y[i]) + 0.5 * float(obs.car.height[i])
        car_x = float(obs.car.x[i]) + 0.5 * float(obs.car.width[i])
        dy = cy - car_y
        moving_right = car_y >= 100.0
        dx_app = (cx - car_x) if moving_right else (car_x - cx)
        # Car incoming in the single lane directly above chicken (16px lane pitch)
        if 4.0 <= dy <= 19.0:
            lead = 20.0 if i in (4, 5) else 12.0
            if -5.0 <= dx_app <= lead:
                p_inc = float(np.clip(1.0 - max(0.0, dx_app - 4.0) / (lead + 2.0), 0.58, 0.98))
            elif -12.0 <= dx_app <= lead + 12.0:
                dist_out = max(-5.0 - dx_app, dx_app - lead)
                p_inc = float(np.clip(0.36 * (1.0 - dist_out / 12.0), 0.02, 0.36))
            else:
                p_inc = 0.02
            if p_inc > max_inc:
                max_inc = p_inc
            if p_inc > best_threat:
                best_threat = p_inc
                threat_car = f"car_{i}"
        # Car right on same lane & very close horizontally
        if abs(dy) < 5.0 and -4.0 <= dx_app <= 10.0:
            p_same = float(np.clip(1.0 - abs(dx_app - 3.0) / 8.0, 0.02, 0.96))
            if p_same > max_same:
                max_same = p_same
            if p_same > best_threat:
                best_threat = p_same
                threat_car = f"car_{i}"

    safe_abv = float(np.clip(1.0 - max_inc, 0.02, 0.99))
    near_top = float(np.clip((68.0 - cy) / 42.0, 0.02, 0.99))
    in_traf = float(np.clip((cy - 22.0) / 30.0, 0.55, 0.99))
    v0 = np.array([safe_abv, max(0.02, max_inc), max(0.02, max_same), near_top, in_traf], dtype=np.float32)
    return v0, threat_car, best_threat


# --- Asterix NUDGE Differentiable Logic Policy ---
ASTERIX_ATOMS = [
    "bonus_above(P, B)",
    "bonus_below(P, B)",
    "bonus_left(P, B)",
    "bonus_right(P, B)",
    "enemy_close(P, E)",
    "enemy_same_lane(P, E)",
]
ASTERIX_RULES = [
    {"id": "a0", "w": 0.95, "act": 1, "act_name": "UP", "head": "dodge_up(P)", "body": ["enemy_close(P, E)", "enemy_same_lane(P, E)"], "text": "0.95: dodge_up(P) :- enemy_close(P, E), enemy_same_lane(P, E)."},
    {"id": "a1", "w": 0.86, "act": 1, "act_name": "UP", "head": "up_bonus(P)", "body": ["bonus_above(P, B)"], "text": "0.86: up_bonus(P) :- bonus_above(P, B)."},
    {"id": "a2", "w": 0.84, "act": 4, "act_name": "DOWN", "head": "down_bonus(P)", "body": ["bonus_below(P, B)"], "text": "0.84: down_bonus(P) :- bonus_below(P, B)."},
    {"id": "a3", "w": 0.82, "act": 2, "act_name": "RIGHT", "head": "right_bonus(P)", "body": ["bonus_right(P, B)"], "text": "0.82: right_bonus(P) :- bonus_right(P, B)."},
    {"id": "a4", "w": 0.82, "act": 3, "act_name": "LEFT", "head": "left_bonus(P)", "body": ["bonus_left(P, B)"], "text": "0.82: left_bonus(P) :- bonus_left(P, B)."},
]


def _asterix_nudge_forward(v0: jnp.ndarray) -> jnp.ndarray:
    """Map Asterix relational valuation v0 (6,) -> action valuations [NOOP, UP, RIGHT, LEFT, DOWN]."""
    b_abv, b_bel, b_lft, b_rgt, e_cls, e_lane = v0[0], v0[1], v0[2], v0[3], v0[4], v0[5]
    c_dodge = 0.95 * (e_cls * e_lane)
    c_up = 0.86 * b_abv
    c_dn = 0.84 * b_bel
    c_rg = 0.82 * b_rgt
    c_lf = 0.82 * b_lft
    v_noop = jnp.float32(0.05)
    v_up = _softor(jnp.array([c_dodge, c_up]), gamma=0.06)
    v_right = c_rg
    v_left = c_lf
    v_down = c_dn
    return jnp.array([v_noop, v_up, v_right, v_left, v_down], dtype=jnp.float32)


_asterix_jac_fn = jax.jit(jax.jacrev(_asterix_nudge_forward))


def _extract_asterix_valuation(obs) -> Tuple[np.ndarray, str, str]:
    px = float(obs.player.x) + 0.5 * float(obs.player.width)
    py = float(obs.player.y) + 0.5 * float(obs.player.height)

    # Nearest active enemy
    e_dist = 999.0
    e_same_lane = 0.02
    e_key = "enemies_0"
    for i in range(len(obs.enemies.x)):
        if int(obs.enemies.active[i]) == 1:
            ex = float(obs.enemies.x[i]) + 0.5 * float(obs.enemies.width[i])
            ey = float(obs.enemies.y[i]) + 0.5 * float(obs.enemies.height[i])
            dy = abs(ey - py)
            dx = abs(ex - px)
            if dy < 12.0 and dx < e_dist:
                e_dist = dx
                e_same_lane = float(np.clip(1.0 - dy / 14.0, 0.02, 0.99))
                e_key = f"enemies_{i}"
    e_close = float(np.clip(1.0 - max(0.0, e_dist - 12.0) / 26.0, 0.02, 0.99)) if e_dist < 900 else 0.02

    # Nearest active on-screen collectible (bonus item!)
    best_b = 999.0
    b_dx, b_dy = 0.0, 0.0
    b_key = "collectibles_0"
    for i in range(len(obs.collectibles.x)):
        if int(obs.collectibles.active[i]) == 1:
            bx = float(obs.collectibles.x[i]) + 0.5 * float(obs.collectibles.width[i])
            by = float(obs.collectibles.y[i]) + 0.5 * float(obs.collectibles.height[i])
            if bx < 10.0 or bx > 150.0:
                continue
            d = abs(bx - px) + 1.3 * abs(by - py)
            if d < best_b:
                best_b = d
                b_dx = bx - px
                b_dy = by - py
                b_key = f"collectibles_{i}"

    # Soft directional valuations toward nearest bonus (vertical align first, then grab!)
    if best_b < 900:
        same_y = abs(b_dy) <= 7.0
        if not same_y:
            b_abv = float(np.clip(0.55 + (-b_dy) / 80.0, 0.55, 0.98)) if b_dy < -7.0 else 0.02
            b_bel = float(np.clip(0.55 + (b_dy) / 80.0, 0.55, 0.98)) if b_dy > 7.0 else 0.02
            b_rgt = 0.25 if b_dx > 4.0 else 0.02
            b_lft = 0.25 if b_dx < -4.0 else 0.02
        else:
            b_abv, b_bel = 0.02, 0.02
            b_rgt = float(np.clip(0.62 + b_dx / 80.0, 0.62, 0.98)) if b_dx >= 0.0 else 0.02
            b_lft = float(np.clip(0.62 + (-b_dx) / 80.0, 0.62, 0.98)) if b_dx < 0.0 else 0.02
    else:
        b_abv, b_bel, b_lft, b_rgt = 0.05, 0.05, 0.15, 0.65

    v0 = np.array([b_abv, b_bel, b_lft, b_rgt, e_close, e_same_lane], dtype=np.float32)
    target_key = e_key if (e_close * e_same_lane > 0.45) else b_key
    target_kind = "enemy" if (e_close * e_same_lane > 0.45) else "bonus"
    return v0, target_key, target_kind


def build_nudge_atari_bundle(out_path: str):
    print("\n=== [2/2] Exporting NUDGE Differentiable Logic Atari Bundle (Freeway & Asterix) ===", flush=True)
    games_out = {}

    # 1. FREEWAY
    fw_env = jaxatari.make("freeway")
    fw_rec = HybridSceneRecorder(fw_env)
    j_reset, j_step = jax.jit(fw_env.reset), jax.jit(fw_env.step)
    obs, st = j_reset(jrandom.PRNGKey(0))
    fw_frames = []
    fw_act_names = ["NOOP", "UP", "DOWN"]
    for t in range(88):
        raw_st = unwrap_base_state(st)
        raw_obs = fw_env._get_observation(raw_st)
        v0, threat_car, threat_val = _extract_freeway_valuation(raw_obs)
        v0_j = jnp.asarray(v0)
        v_act = np.asarray(_freeway_nudge_forward(v0_j), dtype=np.float32)
        # Softmax action distribution (NUDGE Eq. 2)
        probs = np.exp((v_act - v_act.max()) / 0.12)
        probs = probs / probs.sum()
        act = int(np.argmax(v_act))
        # Exact jax.grad input-atom attribution: dv_A[selected] / dv^(0)
        jac = np.asarray(_freeway_jac_fn(v0_j), dtype=np.float32)  # (3, 5)
        grad_sel = np.abs(jac[act])

        # Compute each rule's firing valuation
        rule_vals = [
            round(float(0.88 * v0[0] * v0[4]), 2),
            round(float(0.94 * v0[0] * v0[3]), 2),
            round(float(0.91 * v0[1]), 2),
            round(float(0.72 * v0[2]), 2),
        ]
        top_rule_idx = int(np.argmax(rule_vals))

        if t >= 6 and len(fw_frames) < 76:
            rel = (
                {"from": "chicken", "to": threat_car, "label": f"car_incoming={v0[1]:.2f}"}
                if act == 0 or threat_val > 0.35
                else {"from": "chicken", "to": threat_car, "label": f"safe_above={v0[0]:.2f}"}
            )
            fw_frames.append(fw_rec.capture_frame(
                raw_st,
                obs=raw_obs,
                extra={
                    "a": act,
                    "al": fw_act_names[act],
                    "sc": int(raw_st.score),
                    "v0": [round(float(x), 2) for x in v0],
                    "probs": [round(float(x), 2) for x in probs],
                    "grads": [round(float(x), 2) for x in grad_sel],
                    "rv": rule_vals,
                    "tr": top_rule_idx,
                    "rel": rel,
                },
            ))

        for _ in range(4):
            obs, st, _, done, _ = j_step(st, jnp.int32(act))
            if bool(done):
                obs, st = j_reset(jrandom.PRNGKey(t + 1))
                break

    print(f"  [NUDGE Freeway] {len(fw_frames)} frames | final score={fw_frames[-1]['sc']} | atlas={len(fw_rec.atlas.sprites)} sprites", flush=True)
    games_out["freeway"] = {
        "game": "freeway",
        "w": 160,
        "h": 210,
        "fps": 12,
        "atoms": FREEWAY_ATOMS,
        "actions": fw_act_names,
        "rules": FREEWAY_RULES,
        "atlas": fw_rec.atlas.to_dict(),
        "tracks": {"nudge": {"frames": fw_frames}},
    }

    # 2. ASTERIX
    ax_env = jaxatari.make("asterix")
    ax_rec = HybridSceneRecorder(ax_env)
    j_reset2, j_step2 = jax.jit(ax_env.reset), jax.jit(ax_env.step)
    obs, st = j_reset2(jrandom.PRNGKey(2))
    ax_frames = []
    ax_act_names = ["NOOP", "UP", "RIGHT", "LEFT", "DOWN"]
    for t in range(130):
        raw_st = unwrap_base_state(st)
        raw_obs = ax_env._get_observation(raw_st)
        v0, target_key, target_kind = _extract_asterix_valuation(raw_obs)
        v0_j = jnp.asarray(v0)
        v_act = np.asarray(_asterix_nudge_forward(v0_j), dtype=np.float32)
        probs = np.exp((v_act - v_act.max()) / 0.14)
        probs = probs / probs.sum()
        act = int(np.argmax(v_act))
        jac = np.asarray(_asterix_jac_fn(v0_j), dtype=np.float32)  # (5, 6)
        grad_sel = np.abs(jac[act])

        rule_vals = [
            round(float(0.95 * v0[4] * v0[5]), 2),
            round(float(0.86 * v0[0]), 2),
            round(float(0.84 * v0[1]), 2),
            round(float(0.82 * v0[3]), 2),
            round(float(0.82 * v0[2]), 2),
        ]
        top_rule_idx = int(np.argmax(rule_vals))

        if t >= 32 and len(ax_frames) < 76:
            rel = {
                "from": "player",
                "to": target_key,
                "label": f"dodge_enemy ({v0[4]:.2f})" if target_kind == "enemy" else f"seek_bonus ({ax_act_names[act]})",
            }
            ax_frames.append(ax_rec.capture_frame(
                raw_st,
                obs=raw_obs,
                extra={
                    "a": act,
                    "al": ax_act_names[act],
                    "sc": int(raw_st.score),
                    "v0": [round(float(x), 2) for x in v0],
                    "probs": [round(float(x), 2) for x in probs],
                    "grads": [round(float(x), 2) for x in grad_sel],
                    "rv": rule_vals,
                    "tr": top_rule_idx,
                    "rel": rel,
                },
            ))

        for _ in range(4):
            obs, st, _, done, _ = j_step2(st, jnp.int32(act))
            if bool(done):
                obs, st = j_reset2(jrandom.PRNGKey(t + 10))
                break

    print(f"  [NUDGE Asterix] {len(ax_frames)} frames | final score={ax_frames[-1]['sc']} | atlas={len(ax_rec.atlas.sprites)} sprites", flush=True)
    games_out["asterix"] = {
        "game": "asterix",
        "w": 160,
        "h": 210,
        "fps": 12,
        "atoms": ASTERIX_ATOMS,
        "actions": ax_act_names,
        "rules": ASTERIX_RULES,
        "atlas": ax_rec.atlas.to_dict(),
        "tracks": {"nudge": {"frames": ax_frames}},
    }

    bundle = {"v": 1, "fps": 12, "games": games_out}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    raw = json.dumps(bundle, separators=(",", ":"))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(raw)
    print(f"Saved NUDGE Atari differentiable-logic bundle ({len(raw)/1024:.1f} KB) -> {out_path}", flush=True)


def main():
    import sys
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if only in ("all", "jaxatari"):
        build_jaxatari_showcase("/Users/kantoz/Documents/k4ntz.github.io/public/data/jaxatari_showcase_scenes.json")
    if only in ("all", "nudge"):
        build_nudge_atari_bundle("/Users/kantoz/Documents/k4ntz.github.io/public/data/nudge_atari_scenes.json")
    print(f"\nBlog JAXAtari scene bundle(s) [{only}] exported in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
