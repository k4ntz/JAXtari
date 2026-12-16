"""First-Order Logic Programs & Differentiable Predicate Extractors for all 15 JAXtari-15 Games.

Every game specification defines:
  - `name`: JAXAtari registry name
  - `display`: Human-readable name
  - `category`: JAXtari-15 taxonomy (Shooters, Platformers, Paddle & Ball, Sports, Maze & Sparse)
  - `n_actions`: size of minimal action space
  - `clauses`: list of compact, interpretable Horn clauses (head, action index, Prolog text)
  - `atom_names`: human-readable input predicate names v^(0) (for exact jax.grad explanations)
  - `extract_fn(obs) -> (v0, critic_obs)`: pure-JAX extraction built from `functors.py`
  - `bodies_fn(v0) -> clause_bodies`: pure-JAX Horn-clause body conjunctions from v^(0)
  - `train_updates`, `rollout_len`, `eval_max_steps`: compute-matched training & full-episode eval horizons
  - `paper_ref`: published JAXtari-15 10M-step reference scores (JAXtari-OC & JAXtari-Pixel, Paper Fig. 3)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import jax
import jax.numpy as jnp

from .functors import (
    above,
    angular_relations,
    below,
    closeby,
    exists,
    facing_left,
    facing_right,
    nearest_below,
    nearest_object,
    obj_center,
    on_left,
    on_right,
    same_x,
    same_y,
    smooth_between,
    smooth_gt,
    smooth_lt,
    squeeze_scalar_obj,
    t_and,
    t_not,
)


@dataclass
class GameLogicSpec:
    name: str
    display: str
    category: str
    n_actions: int
    clauses: List[dict]
    atom_names: List[str]
    extract_fn: Callable
    bodies_fn: Callable
    train_updates: int
    rollout_len: int
    eval_max_steps: int
    paper_ref: Dict[str, float]


def _pad_critic_obs(parts: List[jnp.ndarray]) -> jnp.ndarray:
    flat = [jnp.ravel(jnp.asarray(p, dtype=jnp.float32)) for p in parts]
    out = jnp.concatenate(flat)
    return jnp.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)


# ============================================================================
# 1. PONG (Paddle & Ball — 6 actions: 0:NOOP, 1:FIRE, 2:RIGHT(UP), 3:LEFT(DOWN))
# ============================================================================
PONG_CLAUSES = [
    {"id": "pg_c0", "act": 2, "act_name": "UP",   "head": "up_track_ball(X)",   "text": "up_track_ball(X) :- above(P, B), active(B)."},
    {"id": "pg_c1", "act": 3, "act_name": "DOWN", "head": "down_track_ball(X)", "text": "down_track_ball(X) :- below(P, B), active(B)."},
    {"id": "pg_c2", "act": 2, "act_name": "UP",   "head": "up_intercept(X)",    "text": "up_intercept(X) :- above_edge(P, B), close_x(P, B), active(B)."},
    {"id": "pg_c3", "act": 3, "act_name": "DOWN", "head": "down_intercept(X)",  "text": "down_intercept(X) :- below_edge(P, B), close_x(P, B), active(B)."},
    {"id": "pg_c4", "act": 0, "act_name": "NOOP", "head": "noop_aligned(X)",    "text": "noop_aligned(X) :- same_y(P, B), far_x(P, B)."},
    {"id": "pg_c5", "act": 1, "act_name": "FIRE", "head": "fire_serve(X)",      "text": "fire_serve(X) :- ball_inactive(B)."},
]
PONG_ATOMS = [
    "ball_above(P, B)",
    "ball_below(P, B)",
    "ball_above_edge(P, B)",
    "ball_below_edge(P, B)",
    "ball_close_x(P, B)",
    "same_y(P, B)",
    "ball_active(B)",
]


def pong_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    ex, ey, _ = obj_center(obs.enemy)
    bx, by, ba = obj_center(obs.ball)
    v_abv = above(py, by, margin=0.8, scale=1.5) * ba
    v_bel = below(py, by, margin=0.8, scale=1.5) * ba
    v_abv_e = above(py, by - 3.5, margin=0.5, scale=1.5) * ba
    v_bel_e = below(py, by + 3.5, margin=0.5, scale=1.5) * ba
    v_cx = smooth_lt(jnp.abs(px - bx), 48.0, scale=6.0) * ba
    v_sy = same_y(py, by, tol=1.4, scale=1.0) * ba
    v0 = jnp.array([v_abv, v_bel, v_abv_e, v_bel_e, v_cx, v_sy, ba], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, py / 210.0, ex / 160.0, ey / 210.0,
                   bx / 160.0, by / 210.0, (by - py) / 210.0, (bx - px) / 160.0, ba])
    ])
    return v0, cobs


def pong_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    abv, bel, abve, bele, cx, sy, ba = [v0[i] for i in range(7)]
    return jnp.array([abv, bel, abve * cx, bele * cx, sy * t_not(cx), t_not(ba)], dtype=jnp.float32)


# ============================================================================
# 2. BREAKOUT (Paddle & Ball — 4 actions: 0:NOOP, 1:FIRE, 2:RIGHT, 3:LEFT)
# ============================================================================
BREAKOUT_CLAUSES = [
    {"id": "bk_c0", "act": 1, "act_name": "FIRE",  "head": "fire_launch(X)",  "text": "fire_launch(X) :- ball_at_spawn(B)."},
    {"id": "bk_c1", "act": 3, "act_name": "LEFT",  "head": "left_track(X)",   "text": "left_track(X) :- on_left(P, B), ball_in_play(B)."},
    {"id": "bk_c2", "act": 2, "act_name": "RIGHT", "head": "right_track(X)",  "text": "right_track(X) :- on_right(P, B), ball_in_play(B)."},
    {"id": "bk_c3", "act": 3, "act_name": "LEFT",  "head": "left_urgent(X)",  "text": "left_urgent(X) :- on_left(P, B), low_ball(B), ball_in_play(B)."},
    {"id": "bk_c4", "act": 2, "act_name": "RIGHT", "head": "right_urgent(X)", "text": "right_urgent(X) :- on_right(P, B), low_ball(B), ball_in_play(B)."},
    {"id": "bk_c5", "act": 0, "act_name": "NOOP",  "head": "noop_aligned(X)", "text": "noop_aligned(X) :- same_x(P, B), ball_in_play(B)."},
]
BREAKOUT_ATOMS = [
    "ball_at_spawn(B)",
    "ball_left(P, B)",
    "ball_right(P, B)",
    "ball_low(B)",
    "same_x(P, B)",
]


def breakout_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    bx, by, ba = obj_center(obs.ball)
    # In JAXAtari Breakout, unlaunched ball sits at y ≈ 122..124 (center ~124) until FIRE!
    raw_by = obs.ball.y.astype(jnp.float32)
    v_spawn = jnp.maximum(t_not(ba), smooth_lt(jnp.abs(raw_by - 122.0), 1.8, scale=0.6))
    v_l = on_left(px, bx, margin=1.5, scale=1.8) * ba
    v_r = on_right(px, bx, margin=1.5, scale=1.8) * ba
    v_low = smooth_gt(by, 130.0, scale=8.0) * ba
    v_sx = same_x(px, bx, tol=2.0, scale=1.2) * ba
    v0 = jnp.array([v_spawn, v_l, v_r, v_low, v_sx], dtype=jnp.float32)
    b_bot = jnp.mean((obs.blocks_bot.active > 0).astype(jnp.float32))
    b_mid = jnp.mean((obs.blocks_mid.active > 0).astype(jnp.float32))
    b_top = jnp.mean((obs.blocks_top.active > 0).astype(jnp.float32))
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, bx / 160.0, by / 210.0, (bx - px) / 160.0, ba, v_spawn,
                   b_bot, b_mid, b_top, obs.lives.astype(jnp.float32) / 5.0])
    ])
    return v0, cobs


def breakout_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    spw, l, r, low, sx = v0[0], v0[1], v0[2], v0[3], v0[4]
    play = t_not(spw)
    return jnp.array([spw, l * play, r * play, l * low * play, r * low * play, sx * play], dtype=jnp.float32)


# ============================================================================
# 3. FREEWAY (Platformers — 3 actions: 0:NOOP, 1:UP, 2:DOWN; exact k4ntz/NUDGE)
# ============================================================================
FREEWAY_CLAUSES = [
    {"id": "fw_c0", "act": 1, "act_name": "UP",   "head": "up(X)",                "text": "up(X) :- true."},
    {"id": "fw_c1", "act": 0, "act_name": "NOOP", "head": "noop_because_left(X)", "text": "noop_because_left(X) :- on_left(C,P), above_row(C,P), closeby(C,P), bottom5(C)."},
    {"id": "fw_c2", "act": 0, "act_name": "NOOP", "head": "noop_because_right(X)","text": "noop_because_right(X) :- on_right(C,P), above_row(C,P), closeby(C,P), top5(C)."},
    {"id": "fw_c3", "act": 2, "act_name": "DOWN", "head": "down_because_left(X)", "text": "down_because_left(X) :- above_left(C1,P), same_row_left(C2,P), bottom5(C1)."},
    {"id": "fw_c4", "act": 2, "act_name": "DOWN", "head": "down_because_right(X)","text": "down_because_right(X) :- above_right(C1,P), same_row_right(C2,P), top5(C1)."},
]
FREEWAY_ATOMS = [
    "above_left_car(P, C)",
    "above_right_car(P, C)",
    "same_row_left_car(P, C)",
    "same_row_right_car(P, C)",
    "base_up_goal(P)",
]


def freeway_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    cx, cy, _ = obj_center(obs.chicken)
    car_x, car_y, _ = obj_center(obs.car)
    dy_above = cy - car_y
    above_row = smooth_between(dy_above, 4.0, 20.0, scale=1.5)
    s_row = same_y(cy, car_y, tol=6.5, scale=1.5)
    bottom5 = smooth_gt(car_y, 100.0, scale=2.0)
    top5 = smooth_lt(car_y, 100.0, scale=2.0)
    lead = jnp.where((car_y > 85.0) & (car_y < 115.0), 22.0, 14.0)
    l_close = smooth_between(cx - car_x, -5.0, lead, scale=1.8)
    r_close = smooth_between(car_x - cx, -5.0, lead, scale=1.8)

    v_al = exists(above_row * l_close * bottom5, gamma=0.04)
    v_ar = exists(above_row * r_close * top5, gamma=0.04)
    v_sl = exists(s_row * l_close * bottom5, gamma=0.04)
    v_sr = exists(s_row * r_close * top5, gamma=0.04)
    v0 = jnp.array([v_al, v_ar, v_sl, v_sr, jnp.float32(0.92)], dtype=jnp.float32)
    cobs = _pad_critic_obs([jnp.array([cx / 160.0, cy / 210.0]), (car_x - cx) / 160.0, (car_y - cy) / 210.0])
    return v0, cobs


def freeway_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    al, ar, sl, sr, up = v0[0], v0[1], v0[2], v0[3], v0[4]
    return jnp.array([up, al, ar, al * sl, ar * sr], dtype=jnp.float32)


# ============================================================================
# 4. SKIING (Sports — 3 actions: 0:NOOP, 1:RIGHT, 2:LEFT)
#    Exact JAXAtari skier_pos angle table:
#      0..3 -> 270..337.5 (LEFT); 4->22.5, 5->45 (FAST DOWN); 6->67.5, 7..9->90 (RIGHT/BRAKE)
# ============================================================================
SKIING_CLAUSES = [
    {"id": "sk_c0", "act": 2, "act_name": "LEFT",  "head": "left_to_gate(X)",     "text": "left_to_gate(X) :- on_left(P, G_mid), not_angled_left(P)."},
    {"id": "sk_c1", "act": 1, "act_name": "RIGHT", "head": "right_to_gate(X)",    "text": "right_to_gate(X) :- on_right(P, G_mid), not_angled_right(P)."},
    {"id": "sk_c2", "act": 1, "act_name": "RIGHT", "head": "right_unbrake(X)",    "text": "right_unbrake(X) :- hard_left(P)."},
    {"id": "sk_c3", "act": 2, "act_name": "LEFT",  "head": "left_unbrake(X)",     "text": "left_unbrake(X) :- hard_right(P)."},
    {"id": "sk_c4", "act": 1, "act_name": "RIGHT", "head": "right_straighten(X)", "text": "right_straighten(X) :- gate_aligned(P, G), angled_left(P)."},
    {"id": "sk_c5", "act": 2, "act_name": "LEFT",  "head": "left_straighten(X)",  "text": "left_straighten(X) :- gate_aligned(P, G), angled_right(P)."},
    {"id": "sk_c6", "act": 1, "act_name": "RIGHT", "head": "right_dodge_tree(X)", "text": "right_dodge_tree(X) :- tree_ahead_left(P, T), not_hard_right(P)."},
    {"id": "sk_c7", "act": 2, "act_name": "LEFT",  "head": "left_dodge_tree(X)",  "text": "left_dodge_tree(X) :- tree_ahead_right(P, T), not_hard_left(P)."},
    {"id": "sk_c8", "act": 0, "act_name": "NOOP",  "head": "noop_fast_tuck(X)",   "text": "noop_fast_tuck(X) :- facing_down(P), gate_aligned_or_carving(P, G)."},
]
SKIING_ATOMS = [
    "gate_left(P, G)",
    "gate_right(P, G)",
    "gate_aligned(P, G)",
    "angled_left(P)",
    "angled_right(P)",
    "hard_left(P)",
    "hard_right(P)",
    "facing_down(P)",
    "tree_ahead_left(P, T)",
    "tree_ahead_right(P, T)",
]


def skiing_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.skier)
    ori = obs.skier.orientation.astype(jnp.float32)
    # Signed heading relative to fast straight downhill (pos 4=22.5, pos 5=45.0 -> midpoint 33.75):
    #   pos 0..3 -> [-123.75 .. -56.25] (left); pos 4,5 -> [-11.25, +11.25] (down); pos 6..9 -> [+33.75, +56.25] (right)
    signed_deg = jnp.where(ori > 180.0, ori - 360.0, ori) - 33.75

    # Flag pair center is flag.x + 16 (flag_distance = 32)
    fx = obs.flags.x.astype(jnp.float32) + 16.0
    fy = obs.flags.y.astype(jnp.float32)
    fa = (obs.flags.active > 0).astype(jnp.float32)
    gx, gy, _, g_any = nearest_below(px, py, fx, fy, fa, min_dy=-2.0)

    v_gl = on_left(px, gx, margin=4.0, scale=3.0) * g_any
    v_gr = on_right(px, gx, margin=4.0, scale=3.0) * g_any
    v_ga = same_x(px, gx, tol=7.0, scale=2.5) * g_any
    far_x = smooth_gt(jnp.abs(px - gx), 16.0, scale=4.0) * g_any

    # Allow deeper carving (pos 1-2 left / pos 6-7 right) when gate is horizontally far;
    # gentle carve (pos 3 / pos 6) when close; never enter pos 0 or 9 (down_speed=0)
    v_al = smooth_lt(signed_deg, jnp.where(far_x > 0.5, -75.0, -25.0), scale=8.0)
    v_ar = smooth_gt(signed_deg, jnp.where(far_x > 0.5, 42.0, 22.0), scale=8.0)
    v_hl = smooth_lt(signed_deg, -108.0, scale=6.0)   # pos 0 (full stop!)
    v_hr = smooth_gt(signed_deg, 50.0, scale=5.0)     # pos >= 7 (slow/stop!)
    v_dn = smooth_lt(jnp.abs(signed_deg), 22.0, scale=6.0)  # pos 4 or 5 (max downhill speed 1.0!)

    tx, ty, ta = obj_center(obs.trees)
    t_below = smooth_between(ty - py, 4.0, 38.0, scale=4.0) * ta
    t_left = exists(t_below * smooth_between(px - tx, -3.0, 11.0, scale=2.5))
    t_right = exists(t_below * smooth_between(tx - px, 0.0, 11.0, scale=2.5))

    v0 = jnp.array([v_gl, v_gr, v_ga, v_al, v_ar, v_hl, v_hr, v_dn, t_left, t_right], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, signed_deg / 120.0, (gx - px) / 160.0, (gy - py) / 210.0, g_any,
                   obs.successful_gates.astype(jnp.float32) / 20.0]),
        (tx - px) / 160.0,
        (ty - py) / 210.0,
    ])
    return v0, cobs


def skiing_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    gl, gr, ga, al, ar, hl, hr, dn, tl, tr = [v0[i] for i in range(10)]
    carving_ok = jnp.maximum(ga, jnp.maximum(gl * al * t_not(hl), gr * ar * t_not(hr)))
    no_more_gates = t_not(jnp.maximum(jnp.maximum(gl, gr), ga))
    return jnp.array([
        gl * t_not(al),
        gr * t_not(ar),
        hl,
        hr,
        jnp.maximum(ga, no_more_gates) * al,
        jnp.maximum(ga, no_more_gates) * ar,
        tl * t_not(hr),
        tr * t_not(hl),
        jnp.maximum(jnp.maximum(dn * ga, dn * no_more_gates), carving_ok * 0.72),
    ], dtype=jnp.float32)


# ============================================================================
# 5. ENDURO (Sports — 9 acts: 0:N, 1:FIRE, 2:R, 3:L, 4:D, 5:DR, 6:DL, 7:RF, 8:LF)
# ============================================================================
ENDURO_CLAUSES = [
    {"id": "en_c0", "act": 1, "act_name": "FIRE",      "head": "accel_clear(X)",     "text": "accel_clear(X) :- road_clear(P, E), centered_on_road(P)."},
    {"id": "en_c1", "act": 8, "act_name": "LEFTFIRE",  "head": "left_overtake(X)",   "text": "left_overtake(X) :- car_ahead_right(P, E), room_left(P)."},
    {"id": "en_c2", "act": 7, "act_name": "RIGHTFIRE", "head": "right_overtake(X)",  "text": "right_overtake(X) :- car_ahead_left(P, E), room_right(P)."},
    {"id": "en_c3", "act": 8, "act_name": "LEFTFIRE",  "head": "left_fallback(X)",   "text": "left_fallback(X) :- car_ahead_any(P, E), more_room_left(P)."},
    {"id": "en_c4", "act": 7, "act_name": "RIGHTFIRE", "head": "right_fallback(X)",  "text": "right_fallback(X) :- car_ahead_any(P, E), more_room_right(P)."},
    {"id": "en_c5", "act": 8, "act_name": "LEFTFIRE",  "head": "left_from_curb(X)",  "text": "left_from_curb(X) :- near_right_curb(P), safe_left(P, E)."},
    {"id": "en_c6", "act": 7, "act_name": "RIGHTFIRE", "head": "right_from_curb(X)", "text": "right_from_curb(X) :- near_left_curb(P), safe_right(P, E)."},
    {"id": "en_c7", "act": 8, "act_name": "LEFTFIRE",  "head": "follow_curve_l(X)",  "text": "follow_curve_l(X) :- curve_left(R), road_clear(P, E)."},
    {"id": "en_c8", "act": 7, "act_name": "RIGHTFIRE", "head": "follow_curve_r(X)",  "text": "follow_curve_r(X) :- curve_right(R), road_clear(P, E)."},
]
ENDURO_ATOMS = [
    "car_ahead_right(P, E)",
    "car_ahead_left(P, E)",
    "more_room_left(P)",
    "room_left(P)",
    "room_right(P)",
    "near_left_curb(P)",
    "near_right_curb(P)",
    "curve_left(R)",
    "curve_right(R)",
]


def enduro_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    ex, ey, ea = obj_center(obs.enemies)
    rf = obs.road_features.astype(jnp.float32)  # [curve, dist_left, dist_right]
    curve, dist_l, dist_r = rf[0], rf[1], rf[2]

    # Disjoint left vs right ahead cones (zero self-collision!) over 0..56px ahead
    ahead = smooth_between(py - ey, -2.0, 56.0, scale=3.5) * ea
    car_ah_r = exists(ahead * smooth_between(ex - px, 0.0, 22.0, scale=2.5))
    car_ah_l = exists(ahead * smooth_between(px - ex, 0.5, 22.0, scale=2.5))
    more_l = smooth_gt(dist_l - dist_r, 0.0, scale=6.0)

    room_l = smooth_gt(dist_l, 12.0, scale=3.0)
    room_r = smooth_gt(dist_r, 12.0, scale=3.0)
    near_l = smooth_lt(dist_l, 14.0, scale=3.0)
    near_r = smooth_lt(dist_r, 14.0, scale=3.0)
    curv_l = smooth_lt(curve, -4.0, scale=2.5)
    curv_r = smooth_gt(curve, 4.0, scale=2.5)

    v0 = jnp.array([car_ah_r, car_ah_l, more_l, room_l, room_r, near_l, near_r, curv_l, curv_r], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, curve / 15.0, dist_l / 80.0, dist_r / 80.0]),
        (ex - px) / 160.0, (ey - py) / 210.0, ea,
    ])
    return v0, cobs


def enduro_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    car_r, car_l, more_l, rm_l, rm_r, nr_l, nr_r, cl, cr = [v0[i] for i in range(9)]
    any_car = jnp.maximum(car_r, car_l)
    clear = t_not(any_car)
    centered = t_not(jnp.maximum(nr_l, nr_r))
    return jnp.array([
        clear * centered,
        car_r * rm_l,
        car_l * rm_r,
        any_car * more_l * 0.85,
        any_car * t_not(more_l) * 0.85,
        nr_r * t_not(car_l),
        nr_l * t_not(car_r),
        cl * clear * rm_l * 0.7,
        cr * clear * rm_r * 0.7,
    ], dtype=jnp.float32)


# ============================================================================
# 6. PHOENIX (Shooters — 8 acts: 0:N, 1:F, 2:R, 3:L, 4:D, 5:RF, 6:LF, 7:DF)
# ============================================================================
PHOENIX_CLAUSES = [
    {"id": "ph_c0", "act": 1, "act_name": "FIRE",      "head": "fire_aligned(X)",     "text": "fire_aligned(X) :- same_x(P, E), active(E), safe_above(P, M)."},
    {"id": "ph_c1", "act": 6, "act_name": "LEFTFIRE",  "head": "left_aim_enemy(X)",   "text": "left_aim_enemy(X) :- on_left(P, E_near), safe_above(P, M)."},
    {"id": "ph_c2", "act": 5, "act_name": "RIGHTFIRE", "head": "right_aim_enemy(X)",  "text": "right_aim_enemy(X) :- on_right(P, E_near), safe_above(P, M)."},
    {"id": "ph_c3", "act": 6, "act_name": "LEFTFIRE",  "head": "left_dodge_shot(X)",  "text": "left_dodge_shot(X) :- bullet_above_right(P, M), room_left(P)."},
    {"id": "ph_c4", "act": 5, "act_name": "RIGHTFIRE", "head": "right_dodge_shot(X)", "text": "right_dodge_shot(X) :- bullet_above_left(P, M), room_right(P)."},
    {"id": "ph_c5", "act": 4, "act_name": "DOWN",      "head": "shield_imminent(X)",  "text": "shield_imminent(X) :- bullet_imminent(P, M)."},
    {"id": "ph_c6", "act": 1, "act_name": "FIRE",      "head": "fire_boss(X)",        "text": "fire_boss(X) :- same_x(P, Boss), active(Boss)."},
    {"id": "ph_c7", "act": 3, "act_name": "LEFT",      "head": "left_dodge_pure(X)",  "text": "left_dodge_pure(X) :- bullet_above_right(P, M)."},
    {"id": "ph_c8", "act": 2, "act_name": "RIGHT",     "head": "right_dodge_pure(X)", "text": "right_dodge_pure(X) :- bullet_above_left(P, M)."},
]
PHOENIX_ATOMS = [
    "enemy_aligned(P, E)",
    "enemy_left(P, E)",
    "enemy_right(P, E)",
    "boss_aligned(P, B)",
    "bullet_above_right(P, M)",
    "bullet_above_left(P, M)",
    "bullet_imminent(P, M)",
    "room_left(P)",
    "room_right(P)",
]


def phoenix_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    ex, ey, ea = obj_center(obs.enemies)
    bx, by, ba = obj_center(obs.boss)
    mx, my, ma = obj_center(obs.enemy_projectiles)

    all_tx = jnp.concatenate([ex, jnp.atleast_1d(bx)])
    all_ty = jnp.concatenate([ey, jnp.atleast_1d(by)])
    all_ta = jnp.concatenate([ea, jnp.atleast_1d(ba)])

    v_al = exists(same_x(px, all_tx, tol=7.0, scale=2.5) * all_ta)
    ntx, nty, _, nt_any = nearest_object(px, py, all_tx, all_ty, all_ta)
    v_el = on_left(px, ntx, margin=4.0, scale=3.0) * nt_any
    v_er = on_right(px, ntx, margin=4.0, scale=3.0) * nt_any
    v_boss = same_x(px, bx, tol=10.0, scale=3.0) * ba

    m_close = smooth_between(py - my, 2.0, 56.0, scale=4.0) * ma
    b_ar = exists(m_close * smooth_between(mx - px, -2.0, 14.0, scale=2.5))
    b_al = exists(m_close * smooth_between(px - mx, 0.0, 14.0, scale=2.5))
    b_imm = exists(smooth_between(py - my, 0.0, 18.0, scale=3.0) * same_x(px, mx, tol=9.0, scale=2.5) * ma)
    rm_l = smooth_gt(px, 24.0, scale=5.0)
    rm_r = smooth_lt(px, 136.0, scale=5.0)

    v0 = jnp.array([v_al, v_el, v_er, v_boss, b_ar, b_al, b_imm, rm_l, rm_r], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, bx / 160.0, ba]),
        (ex - px) / 160.0, ey / 210.0, ea,
        (mx - px) / 160.0, (my - py) / 210.0, ma,
    ])
    return v0, cobs


def phoenix_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    al, el, er, boss, bar, bal, imm, rml, rmr = [v0[i] for i in range(9)]
    safe = t_not(jnp.maximum(bar, bal))
    return jnp.array([al * safe, el * safe, er * safe, bar * rml, bal * rmr, imm, boss, bar, bal], dtype=jnp.float32)


# ============================================================================
# 7. BEAMRIDER (Shooters — 18 actions)
# ============================================================================
BEAMRIDER_CLAUSES = [
    {"id": "br_c0", "act": 1,  "act_name": "FIRE",      "head": "fire_aligned(X)",     "text": "fire_aligned(X) :- same_x(P, E), active(E), safe_lane(P, H)."},
    {"id": "br_c1", "act": 12, "act_name": "LEFTFIRE",  "head": "left_aim_enemy(X)",   "text": "left_aim_enemy(X) :- on_left(P, E_near), safe_lane(P, H)."},
    {"id": "br_c2", "act": 11, "act_name": "RIGHTFIRE", "head": "right_aim_enemy(X)",  "text": "right_aim_enemy(X) :- on_right(P, E_near), safe_lane(P, H)."},
    {"id": "br_c3", "act": 4,  "act_name": "LEFT",      "head": "left_dodge(X)",       "text": "left_dodge(X) :- hazard_above_right(P, H), room_left(P)."},
    {"id": "br_c4", "act": 3,  "act_name": "RIGHT",     "head": "right_dodge(X)",      "text": "right_dodge(X) :- hazard_above_left(P, H), room_right(P)."},
    {"id": "br_c5", "act": 2,  "act_name": "UP",        "head": "torpedo_boss(X)",     "text": "torpedo_boss(X) :- same_x(P, Mothership), active(Mothership), has_torp."},
    {"id": "br_c6", "act": 4,  "act_name": "LEFT",      "head": "left_coin(X)",        "text": "left_coin(X) :- on_left(P, Coin), active(Coin)."},
    {"id": "br_c7", "act": 3,  "act_name": "RIGHT",     "head": "right_coin(X)",       "text": "right_coin(X) :- on_right(P, Coin), active(Coin)."},
    {"id": "br_c8", "act": 1,  "act_name": "FIRE",      "head": "fire_default(X)",     "text": "fire_default(X) :- true."},
]
BEAMRIDER_ATOMS = [
    "enemy_aligned(P, E)",
    "enemy_left(P, E)",
    "enemy_right(P, E)",
    "hazard_above_right(P, H)",
    "hazard_above_left(P, H)",
    "boss_aligned(P, MS)",
    "coin_left(P, C)",
    "coin_right(P, C)",
    "room_left(P)",
    "room_right(P)",
]


def beamrider_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    ux, uy, ua = obj_center(obs.white_ufo)
    cmx, cmy, cma = obj_center(obs.chasing_meteoroids)
    kx, ky, ka = obj_center(obs.kamikaze)
    msx, msy, msa = obj_center(obs.mothership)
    esx, esy, esa = obj_center(obs.enemy_shots)
    rx, ry, ra = obj_center(obs.falling_rocks)
    cx, cy, ca = obj_center(obs.coins)

    ex = jnp.concatenate([ux, cmx, kx])
    ey = jnp.concatenate([uy, cmy, ky])
    ea = jnp.concatenate([ua, cma, ka])

    hx = jnp.concatenate([esx, rx, cmx, kx])
    hy = jnp.concatenate([esy, ry, cmy, ky])
    ha = jnp.concatenate([esa, ra, cma, ka])

    v_al = exists(same_x(px, ex, tol=10.0, scale=3.0) * ea)
    nex, ney, _, ne_any = nearest_object(px, py, ex, ey, ea)
    v_el = on_left(px, nex, margin=6.0, scale=4.0) * ne_any
    v_er = on_right(px, nex, margin=6.0, scale=4.0) * ne_any

    h_close = smooth_between(py - hy, 2.0, 62.0, scale=5.0) * ha
    h_ar = exists(h_close * smooth_between(hx - px, -3.0, 15.0, scale=3.0))
    h_al = exists(h_close * smooth_between(px - hx, 0.0, 15.0, scale=3.0))

    has_torp = smooth_gt(obs.torpedoes_left.astype(jnp.float32), 0.5, scale=0.3)
    v_ms = same_x(px, msx, tol=12.0, scale=3.5) * msa * has_torp

    ncx, ncy, _, nc_any = nearest_object(px, py, cx, cy, ca)
    v_cl = on_left(px, ncx, margin=5.0, scale=3.5) * nc_any
    v_cr = on_right(px, ncx, margin=5.0, scale=3.5) * nc_any
    rm_l = smooth_gt(px, 32.0, scale=5.0)
    rm_r = smooth_lt(px, 128.0, scale=5.0)

    v0 = jnp.array([v_al, v_el, v_er, h_ar, h_al, v_ms, v_cl, v_cr, rm_l, rm_r], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, obs.torpedoes_left.astype(jnp.float32) / 3.0, msa]),
        (ux - px) / 160.0, uy / 210.0, ua,
        (esx - px) / 160.0, esy / 210.0, esa,
        (cmx - px) / 160.0, cma,
    ])
    return v0, cobs


def beamrider_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    al, el, er, har, hal, ms, cl, cr, rml, rmr = [v0[i] for i in range(10)]
    safe = t_not(jnp.maximum(har, hal))
    return jnp.array([al * safe, el * safe, er * safe, har * rml, hal * rmr, ms, cl, cr, jnp.float32(0.35)], dtype=jnp.float32)


# ============================================================================
# 8. ASTEROIDS (Shooters — 14 acts; edge-triggered trigger aware via missile_cooling!)
# ============================================================================
ASTEROIDS_CLAUSES = [
    {"id": "as_c0", "act": 1,  "act_name": "FIRE",      "head": "fire_aligned(X)",     "text": "fire_aligned(X) :- aim_aligned(P, A_near), gun_ready(P, M)."},
    {"id": "as_c1", "act": 3,  "act_name": "RIGHT",     "head": "turn_cw_aim(X)",      "text": "turn_cw_aim(X) :- turn_cw_to(P, A_near), active(A_near)."},
    {"id": "as_c2", "act": 4,  "act_name": "LEFT",      "head": "turn_ccw_aim(X)",     "text": "turn_ccw_aim(X) :- turn_ccw_to(P, A_near), active(A_near)."},
    {"id": "as_c3", "act": 9,  "act_name": "RIGHTFIRE", "head": "turn_cw_burst(X)",    "text": "turn_cw_burst(X) :- turn_cw_to(P, A_near), gun_ready(P, M), close(P, A)."},
    {"id": "as_c4", "act": 10, "act_name": "LEFTFIRE",  "head": "turn_ccw_burst(X)",   "text": "turn_ccw_burst(X) :- turn_ccw_to(P, A_near), gun_ready(P, M), close(P, A)."},
    {"id": "as_c5", "act": 0,  "act_name": "NOOP",      "head": "release_trigger(X)",  "text": "release_trigger(X) :- aim_aligned(P, A_near), missile_just_fired(P, M)."},
    {"id": "as_c6", "act": 2,  "act_name": "UP",        "head": "thrust_escape(X)",    "text": "thrust_escape(X) :- asteroid_close(P, A), facing_away(P, A)."},
    {"id": "as_c7", "act": 5,  "act_name": "DOWN",      "head": "hyperspace_panic(X)", "text": "hyperspace_panic(X) :- asteroid_imminent(P, A)."},
]
ASTEROIDS_ATOMS = [
    "aim_aligned(P, A)",
    "turn_cw_to(P, A)",
    "turn_ccw_to(P, A)",
    "facing_away(P, A)",
    "gun_ready(P, M)",
    "asteroid_close(P, A)",
    "asteroid_imminent(P, A)",
]


def asteroids_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    ori = obs.player.orientation.astype(jnp.float32)
    ang = (16.0 - ori) * (2.0 * jnp.pi / 16.0)
    ux = jnp.sin(ang)
    uy = -jnp.cos(ang)

    ax, ay, aa = obj_center(obs.asteroids)
    nax, nay, ndist, any_a = nearest_object(px, py, ax, ay, aa)

    # Edge-triggered fire fix: in Atari Asteroids, holding FIRE blocks missile_rdy!
    # Check obs.missiles: if a missile was just spawned near the ship (dist < 28) OR both
    # slots are already active, gun_ready drops to 0 so the agent releases FIRE for 1 step!
    mx, my, ma = obj_center(obs.missiles)
    just_fired = exists(closeby(px, py, mx, my, rad=26.0, scale=4.0) * ma)
    both_busy = jnp.prod(ma)
    gun_ready = t_not(jnp.maximum(just_fired, both_busy))

    aligned, cw, ccw, away = angular_relations(px, py, ux, uy, nax, nay, align_cos=0.90)
    v_al = aligned * any_a
    v_cw = cw * any_a
    v_ccw = ccw * any_a
    v_away = away * any_a
    v_close = smooth_lt(ndist, 42.0, scale=6.0) * any_a
    v_imm = smooth_lt(ndist, 16.0, scale=3.0) * any_a

    v0 = jnp.array([v_al, v_cw, v_ccw, v_away, gun_ready, v_close, v_imm], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, py / 210.0, ux, uy, gun_ready,
                   (nax - px) / 160.0, (nay - py) / 210.0, ndist / 160.0, any_a]),
        (ax[:8] - px) / 160.0, (ay[:8] - py) / 210.0, aa[:8],
    ])
    return v0, cobs


def asteroids_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    al, cw, ccw, away, ready, cl, imm = [v0[i] for i in range(7)]
    return jnp.array([
        al * ready,
        cw,
        ccw,
        cw * ready * cl,
        ccw * ready * cl,
        al * t_not(ready),
        cl * away,
        imm,
    ], dtype=jnp.float32)


# ============================================================================
# 9. SEAQUEST (Shooters — 18 acts; directional evasion + center-lane shooting!)
# ============================================================================
SEAQUEST_CLAUSES = [
    {"id": "sq_c0",  "act": 2,  "act_name": "UP",        "head": "up_air(X)",          "text": "up_air(X) :- oxygen_low(O), underwater(P)."},
    {"id": "sq_c1",  "act": 2,  "act_name": "UP",        "head": "up_rescue(X)",       "text": "up_rescue(X) :- divers_full(D), underwater(P)."},
    {"id": "sq_c2",  "act": 5,  "act_name": "DOWN",      "head": "down_dive(X)",       "text": "down_dive(X) :- at_surface(P), oxygen_full(O)."},
    {"id": "sq_c3",  "act": 0,  "act_name": "NOOP",      "head": "refill_surface(X)",  "text": "refill_surface(X) :- at_surface(P), not_oxygen_full(O)."},
    {"id": "sq_c4",  "act": 10, "act_name": "UPFIRE",    "head": "up_evade_shoot(X)",  "text": "up_evade_shoot(X) :- threat_close_below(P, T), deep_enough(P)."},
    {"id": "sq_c5",  "act": 13, "act_name": "DOWNFIRE",  "head": "down_evade_shoot(X)","text": "down_evade_shoot(X) :- threat_close_above(P, T), room_below(P)."},
    {"id": "sq_c6",  "act": 12, "act_name": "LEFTFIRE",  "head": "shoot_left(X)",      "text": "shoot_left(X) :- enemy_same_y_left(P, E), safe(P, T), not_left_wall(P)."},
    {"id": "sq_c7",  "act": 11, "act_name": "RIGHTFIRE", "head": "shoot_right(X)",     "text": "shoot_right(X) :- enemy_same_y_right(P, E), safe(P, T), not_right_wall(P)."},
    {"id": "sq_c8",  "act": 11, "act_name": "RIGHTFIRE", "head": "recenter_right(X)",  "text": "recenter_right(X) :- near_left_edge(P), underwater(P), safe(P, T)."},
    {"id": "sq_c9",  "act": 12, "act_name": "LEFTFIRE",  "head": "recenter_left(X)",   "text": "recenter_left(X) :- near_right_edge(P), underwater(P), safe(P, T)."},
    {"id": "sq_c10", "act": 10, "act_name": "UPFIRE",    "head": "up_to_enemy(X)",     "text": "up_to_enemy(X) :- enemy_above(P, E), deep_enough(P), safe(P, T)."},
    {"id": "sq_c11", "act": 13, "act_name": "DOWNFIRE",  "head": "down_to_enemy(X)",   "text": "down_to_enemy(X) :- enemy_below(P, E), underwater(P), safe(P, T)."},
]
SEAQUEST_ATOMS = [
    "oxygen_low(O)",
    "oxygen_full(O)",
    "at_surface(P)",
    "deep_enough(P)",
    "divers_full(D)",
    "threat_close_below(P, T)",
    "threat_close_above(P, T)",
    "enemy_same_y_left(P, E)",
    "enemy_same_y_right(P, E)",
    "enemy_above(P, E)",
    "enemy_below(P, E)",
    "near_left_edge(P)",
    "near_right_edge(P)",
]


def seaquest_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    ex, ey, ea = obj_center(obs.enemies)
    dx, dy, da = obj_center(obs.divers)
    mx, my, ma = obj_center(obs.projectiles)

    ox = obs.oxygen_level.astype(jnp.float32)
    cdiv = obs.collected_divers.astype(jnp.float32)

    raw_py = obs.player.y.astype(jnp.float32)
    # Exact surface is y == 46.0 (y == 47 is still underwater and does NOT refill oxygen!)
    v_surf = smooth_lt(raw_py, 46.4, scale=0.35)
    v_deep = smooth_gt(raw_py, 68.0, scale=4.0)
    v_oxlow = smooth_lt(ox, 20.0, scale=3.0)
    v_oxfull = smooth_gt(ox, 58.0, scale=2.5)
    v_dfull = smooth_gt(cdiv, 5.5, scale=0.4)
    has_diver = smooth_gt(cdiv, 0.5, scale=0.3)

    e_on = ea * smooth_between(ex, 6.0, 154.0, scale=2.0)
    sy_e = same_y(py, ey, tol=11.0, scale=2.5) * e_on
    v_esl = exists(sy_e * on_left(px, ex, margin=4.0, scale=3.0))
    v_esr = exists(sy_e * on_right(px, ex, margin=4.0, scale=3.0))

    # Directional threat evasion: dodge UP if threat is at/below our y; dodge DOWN if above!
    tx = jnp.concatenate([ex, mx])
    ty = jnp.concatenate([ey, my])
    ta = jnp.concatenate([e_on, ma])
    close_x = smooth_lt(jnp.abs(px - tx), 36.0, scale=5.0) * ta
    v_thr_bel = exists(close_x * smooth_between(ty - py, -2.0, 18.0, scale=3.0))
    v_thr_abv = exists(close_x * smooth_between(py - ty, 2.0, 18.0, scale=3.0))

    # Target nearest diver if collected_divers == 0 (need >=1 diver to surface safely!), else nearest enemy
    ndx, ndy, _, nd_any = nearest_object(px, py, dx, dy, da)
    nex, ney, _, ne_any = nearest_object(px, py, ex, ey, e_on)
    seek_div = t_not(has_diver) * nd_any
    gx = jnp.where(seek_div > 0.5, ndx, nex)
    gy = jnp.where(seek_div > 0.5, ndy, ney)
    g_any = jnp.where(seek_div > 0.5, nd_any, ne_any)
    v_eabv = above(py, gy, margin=9.0, scale=3.0) * g_any
    v_ebel = below(py, gy, margin=9.0, scale=3.0) * g_any

    v_nl = smooth_lt(px, 48.0, scale=5.0)
    v_nr = smooth_gt(px, 112.0, scale=5.0)

    v0 = jnp.array([v_oxlow, v_oxfull, v_surf, v_deep, v_dfull, v_thr_bel, v_thr_abv,
                    v_esl, v_esr, v_eabv, v_ebel, v_nl, v_nr], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, py / 210.0, ox / 64.0, cdiv / 6.0,
                   (nex - px) / 160.0, (ney - py) / 210.0, ne_any]),
        (mx - px) / 160.0, (my - py) / 210.0, ma,
    ])
    return v0, cobs


def seaquest_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    oxl, oxf, surf, deep, dful, th_b, th_a, esl, esr, eabv, ebel, nl, nr = [v0[i] for i in range(13)]
    und = t_not(surf)
    ox_ok = t_not(oxl)
    thr = jnp.maximum(th_b, th_a)
    safe = t_not(thr)
    in_line = jnp.maximum(esl, esr)
    near_w = jnp.maximum(nl, nr)
    return jnp.array([
        oxl * und,
        dful * und,
        surf * oxf,
        surf * t_not(oxf),
        th_b * deep,
        th_a * und,
        esl * safe * ox_ok * t_not(nl),
        esr * safe * ox_ok * t_not(nr),
        nl * und * ox_ok * safe,
        nr * und * ox_ok * safe,
        eabv * deep * ox_ok * safe * t_not(in_line) * t_not(near_w) * 0.75,
        ebel * und * ox_ok * safe * t_not(in_line) * t_not(near_w) * 0.75,
    ], dtype=jnp.float32)


# ============================================================================
# 10. TENNIS (Sports — 18 actions; court-side baseline + cross-court winners!)
# ============================================================================
TENNIS_CLAUSES = [
    {"id": "tn_c0", "act": 1,  "act_name": "FIRE",          "head": "serve_ball(X)",      "text": "serve_ball(X) :- is_serving(S)."},
    {"id": "tn_c1", "act": 12, "act_name": "LEFTFIRE",      "head": "winner_left(X)",     "text": "winner_left(X) :- ball_close(P, B), enemy_right_side(E)."},
    {"id": "tn_c2", "act": 11, "act_name": "RIGHTFIRE",     "head": "winner_right(X)",    "text": "winner_right(X) :- ball_close(P, B), enemy_left_side(E)."},
    {"id": "tn_c3", "act": 15, "act_name": "UPLEFTFIRE",    "head": "upleft_intercept(X)","text": "upleft_intercept(X) :- target_above(P, T), target_left(P, T)."},
    {"id": "tn_c4", "act": 14, "act_name": "UPRIGHTFIRE",   "head": "upright_intercept(X)","text": "upright_intercept(X) :- target_above(P, T), target_right(P, T)."},
    {"id": "tn_c5", "act": 17, "act_name": "DOWNLEFTFIRE",  "head": "downleft_intercept(X)","text": "downleft_intercept(X) :- target_below(P, T), target_left(P, T)."},
    {"id": "tn_c6", "act": 16, "act_name": "DOWNRIGHTFIRE", "head": "downright_intercept(X)","text": "downright_intercept(X) :- target_below(P, T), target_right(P, T)."},
    {"id": "tn_c7", "act": 4,  "act_name": "LEFT",          "head": "left_track(X)",      "text": "left_track(X) :- target_left(P, T), same_target_y(P, T)."},
    {"id": "tn_c8", "act": 3,  "act_name": "RIGHT",         "head": "right_track(X)",     "text": "right_track(X) :- target_right(P, T), same_target_y(P, T)."},
    {"id": "tn_c9", "act": 2,  "act_name": "UP",            "head": "up_baseline(X)",     "text": "up_baseline(X) :- target_above(P, T), same_target_x(P, T)."},
    {"id": "tn_c10","act": 5,  "act_name": "DOWN",          "head": "down_baseline(X)",   "text": "down_baseline(X) :- target_below(P, T), same_target_x(P, T)."},
]
TENNIS_ATOMS = [
    "is_serving(S)",
    "ball_close(P, B)",
    "enemy_right_side(E)",
    "target_left(P, T)",
    "target_right(P, T)",
    "target_above(P, T)",
    "target_below(P, T)",
    "same_target_x(P, T)",
    "same_target_y(P, T)",
]


def tennis_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    ex, ey, _ = obj_center(obs.enemy)
    bx, by, ba = obj_center(obs.ball)
    srv = (obs.is_serving_state > 0.5).astype(jnp.float32)

    on_top = (py < ey).astype(jnp.float32)
    ball_on_my_side = jnp.where(on_top > 0.5, (by < 104.0).astype(jnp.float32), (by > 92.0).astype(jnp.float32))
    home_y = jnp.where(on_top > 0.5, jnp.float32(44.0), jnp.float32(148.0))
    tx = bx
    ty = jnp.where(ball_on_my_side > 0.5, jnp.clip(by, jnp.where(on_top > 0.5, 20.0, 108.0), jnp.where(on_top > 0.5, 78.0, 172.0)), home_y)

    v_cl = closeby(px, py, bx, by, rad=15.0, scale=3.0) * ba * ball_on_my_side
    v_er = smooth_gt(ex, 80.0, scale=8.0)
    v_l = on_left(px, tx, margin=2.5, scale=2.5) * ba
    v_r = on_right(px, tx, margin=2.5, scale=2.5) * ba
    v_abv = above(py, ty, margin=3.5, scale=2.5) * ba
    v_bel = below(py, ty, margin=3.5, scale=2.5) * ba
    v_sx = same_x(px, tx, tol=5.0, scale=2.0) * ba
    v_sy = same_y(py, ty, tol=6.0, scale=2.5) * ba

    v0 = jnp.array([srv, v_cl, v_er, v_l, v_r, v_abv, v_bel, v_sx, v_sy], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, py / 210.0, ex / 160.0, ey / 210.0,
                   bx / 160.0, by / 210.0, (tx - px) / 160.0, (ty - py) / 210.0, on_top, srv, ba])
    ])
    return v0, cobs


def tennis_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    srv, cl, er, l, r, abv, bel, sx, sy = [v0[i] for i in range(9)]
    not_cl = t_not(cl)
    return jnp.array([
        srv,
        cl * er,
        cl * t_not(er),
        abv * l * not_cl,
        abv * r * not_cl,
        bel * l * not_cl,
        bel * r * not_cl,
        l * sy * not_cl,
        r * sy * not_cl,
        abv * sx * not_cl,
        bel * sx * not_cl,
    ], dtype=jnp.float32)


# ============================================================================
# 11. MSPACMAN (Maze & Sparse — 9 acts; already 2,214 untrained!)
# ============================================================================
MSPACMAN_CLAUSES = [
    {"id": "mp_c0",  "act": 1, "act_name": "UP",    "head": "up_pellet(X)",      "text": "up_pellet(X) :- above(P, Pel_near), safe_from_ghosts(P, G)."},
    {"id": "mp_c1",  "act": 4, "act_name": "DOWN",  "head": "down_pellet(X)",    "text": "down_pellet(X) :- below(P, Pel_near), safe_from_ghosts(P, G)."},
    {"id": "mp_c2",  "act": 3, "act_name": "LEFT",  "head": "left_pellet(X)",    "text": "left_pellet(X) :- on_left(P, Pel_near), safe_from_ghosts(P, G)."},
    {"id": "mp_c3",  "act": 2, "act_name": "RIGHT", "head": "right_pellet(X)",   "text": "right_pellet(X) :- on_right(P, Pel_near), safe_from_ghosts(P, G)."},
    {"id": "mp_c4",  "act": 1, "act_name": "UP",    "head": "up_flee_ghost(X)",  "text": "up_flee_ghost(X) :- danger_ghost_close(P, G), below(P, G)."},
    {"id": "mp_c5",  "act": 4, "act_name": "DOWN",  "head": "down_flee_ghost(X)","text": "down_flee_ghost(X) :- danger_ghost_close(P, G), above(P, G)."},
    {"id": "mp_c6",  "act": 3, "act_name": "LEFT",  "head": "left_flee_ghost(X)","text": "left_flee_ghost(X) :- danger_ghost_close(P, G), on_right(P, G)."},
    {"id": "mp_c7",  "act": 2, "act_name": "RIGHT", "head": "right_flee_ghost(X)","text": "right_flee_ghost(X) :- danger_ghost_close(P, G), on_left(P, G)."},
    {"id": "mp_c8",  "act": 1, "act_name": "UP",    "head": "up_hunt_blue(X)",   "text": "up_hunt_blue(X) :- scared_ghost_close(P, G), above(P, G)."},
    {"id": "mp_c9",  "act": 4, "act_name": "DOWN",  "head": "down_hunt_blue(X)", "text": "down_hunt_blue(X) :- scared_ghost_close(P, G), below(P, G)."},
    {"id": "mp_c10", "act": 3, "act_name": "LEFT",  "head": "left_hunt_blue(X)", "text": "left_hunt_blue(X) :- scared_ghost_close(P, G), on_left(P, G)."},
    {"id": "mp_c11", "act": 2, "act_name": "RIGHT", "head": "right_hunt_blue(X)","text": "right_hunt_blue(X) :- scared_ghost_close(P, G), on_right(P, G)."},
]
MSPACMAN_ATOMS = [
    "pellet_above(P, Pel)",
    "pellet_below(P, Pel)",
    "pellet_left(P, Pel)",
    "pellet_right(P, Pel)",
    "danger_ghost_close(P, G)",
    "danger_above(P, G)",
    "danger_below(P, G)",
    "danger_left(P, G)",
    "danger_right(P, G)",
    "scared_ghost_close(P, G)",
    "scared_above(P, G)",
    "scared_below(P, G)",
    "scared_left(P, G)",
    "scared_right(P, G)",
]


def mspacman_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    gx, gy, ga = obj_center(obs.ghosts)
    gmode = obs.ghosts.state.astype(jnp.int32)
    is_scared = ((gmode == 3) | (gmode == 4)).astype(jnp.float32) * ga
    is_danger = (gmode <= 2).astype(jnp.float32) * ga

    pel_x, pel_y, pel_a = obj_center(obs.pellets)
    pp_x, pp_y, pp_a = obj_center(obs.power_pellets)
    all_px = jnp.concatenate([pel_x, pp_x])
    all_py = jnp.concatenate([pel_y, pp_y])
    all_pa = jnp.concatenate([pel_a, pp_a])
    tx, ty, _, t_any = nearest_object(px, py, all_px, all_py, all_pa)

    v_pa = above(py, ty, margin=2.0, scale=3.0) * t_any
    v_pb = below(py, ty, margin=2.0, scale=3.0) * t_any
    v_pl = on_left(px, tx, margin=2.0, scale=3.0) * t_any
    v_pr = on_right(px, tx, margin=2.0, scale=3.0) * t_any

    dgx, dgy, dg_d, dg_any = nearest_object(px, py, gx, gy, is_danger)
    v_dcl = smooth_lt(dg_d, 26.0, scale=5.0) * dg_any
    v_dabv = above(py, dgy, margin=2.0, scale=3.0) * dg_any
    v_dbel = below(py, dgy, margin=2.0, scale=3.0) * dg_any
    v_dl = on_left(px, dgx, margin=2.0, scale=3.0) * dg_any
    v_dr = on_right(px, dgx, margin=2.0, scale=3.0) * dg_any

    sgx, sgy, sg_d, sg_any = nearest_object(px, py, gx, gy, is_scared)
    v_scl = smooth_lt(sg_d, 48.0, scale=7.0) * sg_any
    v_sabv = above(py, sgy, margin=2.0, scale=3.0) * sg_any
    v_sbel = below(py, sgy, margin=2.0, scale=3.0) * sg_any
    v_sl = on_left(px, sgx, margin=2.0, scale=3.0) * sg_any
    v_sr = on_right(px, sgx, margin=2.0, scale=3.0) * sg_any

    v0 = jnp.array([v_pa, v_pb, v_pl, v_pr, v_dcl, v_dabv, v_dbel, v_dl, v_dr,
                    v_scl, v_sabv, v_sbel, v_sl, v_sr], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, py / 210.0, (tx - px) / 160.0, (ty - py) / 210.0, jnp.mean(pel_a)]),
        (gx - px) / 160.0, (gy - py) / 210.0, is_scared,
    ])
    return v0, cobs


def mspacman_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    pa, pb, pl, pr, dcl, dabv, dbel, dl, dr, scl, sabv, sbel, sl, sr = [v0[i] for i in range(14)]
    safe = t_not(dcl)
    return jnp.array([
        pa * safe, pb * safe, pl * safe, pr * safe,
        dcl * dbel, dcl * dabv, dcl * dr, dcl * dl,
        scl * sabv, scl * sbel, scl * sl, scl * sr,
    ], dtype=jnp.float32)


# ============================================================================
# 12. FROSTBITE (Platformers — 18 acts; exact igloo door entry at x=122 + UP!)
# ============================================================================
FROSTBITE_CLAUSES = [
    {"id": "fb_c0",  "act": 2, "act_name": "UP",    "head": "enter_igloo_door(X)", "text": "enter_igloo_door(X) :- igloo_done, on_shore(P), at_igloo_door(P)."},
    {"id": "fb_c1",  "act": 3, "act_name": "RIGHT", "head": "walk_right_igloo(X)", "text": "walk_right_igloo(X) :- igloo_done, on_shore(P), left_of_igloo(P)."},
    {"id": "fb_c2",  "act": 4, "act_name": "LEFT",  "head": "walk_left_igloo(X)",  "text": "walk_left_igloo(X) :- igloo_done, on_shore(P), right_of_igloo(P)."},
    {"id": "fb_c3",  "act": 2, "act_name": "UP",    "head": "jump_up_igloo(X)",    "text": "jump_up_igloo(X) :- igloo_done, on_ice(P), safe_floe_above(P, I)."},
    {"id": "fb_c4",  "act": 5, "act_name": "DOWN",  "head": "jump_down_white(X)",  "text": "jump_down_white(X) :- not_igloo_done, not_bottom_row(P), white_floe_below_safe(P, I)."},
    {"id": "fb_c5",  "act": 2, "act_name": "UP",    "head": "jump_up_white(X)",    "text": "jump_up_white(X) :- not_igloo_done, white_floe_above_safe(P, I)."},
    {"id": "fb_c6",  "act": 0, "act_name": "NOOP",  "head": "ride_floe_wait(X)",   "text": "ride_floe_wait(X) :- on_ice(P), centered_x(P), safe_from_obs(P, O)."},
    {"id": "fb_c7",  "act": 4, "act_name": "LEFT",  "head": "recenter_left(X)",    "text": "recenter_left(X) :- near_right_edge(P)."},
    {"id": "fb_c8",  "act": 3, "act_name": "RIGHT", "head": "recenter_right(X)",   "text": "recenter_right(X) :- near_left_edge(P)."},
    {"id": "fb_c9",  "act": 5, "act_name": "DOWN",  "head": "hop_safe_down(X)",    "text": "hop_safe_down(X) :- not_igloo_done, not_bottom_row(P), safe_floe_below(P, I)."},
    {"id": "fb_c10", "act": 2, "act_name": "UP",    "head": "hop_safe_up(X)",      "text": "hop_safe_up(X) :- not_igloo_done, on_bottom_row(P), safe_floe_above(P, I)."},
]
FROSTBITE_ATOMS = [
    "igloo_done(G)",
    "on_shore(P)",
    "on_bottom_row(P)",
    "white_floe_below_safe(P, I)",
    "white_floe_above_safe(P, I)",
    "safe_floe_above(P, I)",
    "safe_floe_below(P, I)",
    "near_left_edge(P)",
    "near_right_edge(P)",
    "obs_close_same_row(P, O)",
    "at_igloo_door(P)",
    "left_of_igloo(P)",
]


def frostbite_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    bx = obs.bailey.x.astype(jnp.float32)
    px, py, _ = obj_center(obs.bailey)
    # Bailey's feet (y + 18 -> 74 shore, 102, 127, 152, 177) vs ice top y ([98, 122, 147, 172])
    p_bot = obs.bailey.y.astype(jnp.float32) + obs.bailey.height.astype(jnp.float32)
    ix, _, ia = obj_center(obs.ice_grid)
    iy = obs.ice_grid.y.astype(jnp.float32)
    ivid = obs.ice_grid.visual_id.astype(jnp.int32)  # 0=white (unvisited), 1=blue
    iw = obs.ice_grid.width.astype(jnp.float32)
    in_bounds = ia * smooth_between(ix, 20.0, 140.0, scale=4.0)
    is_white = (ivid == 0).astype(jnp.float32) * in_bounds

    ox, oy, oa = obj_center(obs.obstacles)
    ig_done = smooth_gt(obs.igloo_progress.astype(jnp.float32), 15.5, scale=0.4)
    # Exact shore check: bailey_y == 56 -> p_bot == 74 (Row 0 is bailey_y == 84 -> p_bot == 102)
    on_shore = smooth_lt(p_bot, 86.0, scale=3.0)
    on_bot = smooth_gt(p_bot, 166.0, scale=4.0)

    f_dir = jnp.where(obs.ice_grid.orientation < 180.0, jnp.float32(3.5), jnp.float32(-3.5))
    pred_ix = ix + f_dir
    below_row = smooth_between(iy - p_bot, 12.0, 32.0, scale=2.5)
    above_row = smooth_between(p_bot - iy, 18.0, 38.0, scale=2.5)
    x_safe = smooth_lt(jnp.abs(px - pred_ix), jnp.maximum(iw * 0.36, 6.5), scale=2.0)

    any_white_below = exists(is_white * smooth_gt(iy - p_bot, 10.0, scale=3.0))
    any_white_above = exists(is_white * smooth_gt(p_bot - iy, 16.0, scale=3.0))

    # Row 0 (p_bot ~ 102): jumping UP lands safely on shore!
    s_abv = jnp.maximum(exists(in_bounds * above_row * x_safe), smooth_between(p_bot, 86.0, 114.0, scale=3.0))
    s_bel = exists(in_bounds * below_row * x_safe)
    w_bel = jnp.maximum(exists(is_white * below_row * x_safe), any_white_below * s_bel)
    w_abv = jnp.maximum(exists(is_white * above_row * x_safe), any_white_above * s_abv * t_not(any_white_below))

    near_l = smooth_lt(px, 34.0, scale=5.0)
    near_r = smooth_gt(px, 126.0, scale=5.0)
    obs_cl = exists(same_y(py, oy, tol=12.0, scale=3.0) * smooth_lt(jnp.abs(px - ox), 20.0, scale=3.5) * oa)
    # Exact JAXAtari TARGET_IGLOO_X = 122 (door half-width = 4 -> x in [119, 126])!
    at_door = smooth_lt(jnp.abs(bx - 122.0), 3.0, scale=1.0)
    left_ig = smooth_lt(bx, 120.5, scale=1.5)

    v0 = jnp.array([ig_done, on_shore, on_bot, w_bel, w_abv, s_abv, s_bel, near_l, near_r, obs_cl, at_door, left_ig], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, py / 210.0, obs.igloo_progress.astype(jnp.float32) / 16.0,
                   obs.temperature.astype(jnp.float32) / 45.0, w_bel, w_abv, s_abv, s_bel, at_door, obs_cl]),
        (ox[:6] - px) / 160.0, (oy[:6] - py) / 210.0, oa[:6],
    ])
    return v0, cobs


def frostbite_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    igd, shr, bot, wbel, wabv, sabv, sbel, nl, nr, obscl, door, lig = [v0[i] for i in range(12)]
    not_igd = t_not(igd)
    not_bot = t_not(bot)
    on_ice = t_not(shr)
    centered = t_not(jnp.maximum(nl, nr))
    return jnp.array([
        igd * shr * door,
        igd * shr * lig * t_not(door),
        igd * shr * t_not(lig) * t_not(door),
        igd * on_ice * sabv,
        not_igd * not_bot * wbel,
        not_igd * wabv,
        on_ice * centered * t_not(obscl) * 0.55,
        nr * not_igd,
        nl * not_igd,
        not_igd * not_bot * sbel * 0.65,
        not_igd * bot * sabv * 0.85,
    ], dtype=jnp.float32)


# ============================================================================
# 13. KANGAROO (Platformers — 18 acts; directional punch + dodge falling coconuts!)
# ============================================================================
KANGAROO_CLAUSES = [
    {"id": "kg_c0",  "act": 2,  "act_name": "UP",        "head": "up_ladder(X)",       "text": "up_ladder(X) :- on_climbable_ladder(P, L), safe_falling(P, FK)."},
    {"id": "kg_c1",  "act": 3,  "act_name": "RIGHT",     "head": "right_to_ladder(X)", "text": "right_to_ladder(X) :- on_right(P, L_floor), not_on_ladder(P, L)."},
    {"id": "kg_c2",  "act": 4,  "act_name": "LEFT",      "head": "left_to_ladder(X)",  "text": "left_to_ladder(X) :- on_left(P, L_floor), not_on_ladder(P, L)."},
    {"id": "kg_c3",  "act": 3,  "act_name": "RIGHT",     "head": "right_to_child(X)",  "text": "right_to_child(X) :- on_top_floor(P), on_right(P, Child)."},
    {"id": "kg_c4",  "act": 4,  "act_name": "LEFT",      "head": "left_to_child(X)",   "text": "left_to_child(X) :- on_top_floor(P), on_left(P, Child)."},
    {"id": "kg_c5",  "act": 11, "act_name": "RIGHTFIRE", "head": "punch_monkey_r(X)",  "text": "punch_monkey_r(X) :- monkey_close_right(P, M)."},
    {"id": "kg_c6",  "act": 12, "act_name": "LEFTFIRE",  "head": "punch_monkey_l(X)",  "text": "punch_monkey_l(X) :- monkey_close_left(P, M)."},
    {"id": "kg_c7",  "act": 6,  "act_name": "UPRIGHT",   "head": "jump_coconut_r(X)",  "text": "jump_coconut_r(X) :- thrown_low_close(P, K), facing_right(P)."},
    {"id": "kg_c8",  "act": 7,  "act_name": "UPLEFT",    "head": "jump_coconut_l(X)",  "text": "jump_coconut_l(X) :- thrown_low_close(P, K), facing_left(P)."},
    {"id": "kg_c9",  "act": 5,  "act_name": "DOWN",      "head": "duck_coconut(X)",    "text": "duck_coconut(X) :- thrown_high_close(P, K)."},
    {"id": "kg_c10", "act": 4,  "act_name": "LEFT",      "head": "sidestep_fall_l(X)", "text": "sidestep_fall_l(X) :- falling_coconut_above_r(P, FK)."},
    {"id": "kg_c11", "act": 3,  "act_name": "RIGHT",     "head": "sidestep_fall_r(X)", "text": "sidestep_fall_r(X) :- falling_coconut_above_l(P, FK)."},
]
KANGAROO_ATOMS = [
    "on_climbable_ladder(P, L)",
    "ladder_right(P, L)",
    "ladder_left(P, L)",
    "on_top_floor(P)",
    "child_right(P, C)",
    "child_left(P, C)",
    "monkey_close_right(P, M)",
    "monkey_close_left(P, M)",
    "thrown_low_close(P, K)",
    "thrown_high_close(P, K)",
    "falling_above_r(P, FK)",
    "falling_above_l(P, FK)",
    "facing_right(P)",
]


def kangaroo_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    p_bot = obs.player.y.astype(jnp.float32) + obs.player.height.astype(jnp.float32)
    ori = obs.player.orientation.astype(jnp.float32)

    lx, ly, la = obj_center(obs.ladders)
    l_top = obs.ladders.y.astype(jnp.float32)
    l_bot = obs.ladders.y.astype(jnp.float32) + obs.ladders.height.astype(jnp.float32)

    vert_on_lad = la * smooth_gt(p_bot, l_top - 4.0, scale=2.0) * smooth_lt(p_bot, l_bot + 10.0, scale=2.5)
    v_onl = exists(vert_on_lad * same_x(px, lx, tol=6.0, scale=1.5))

    floor_lad = la * smooth_lt(l_top, p_bot - 6.0, scale=2.5) * smooth_gt(l_bot, p_bot - 14.0, scale=2.5)
    nlx, nly, _, nl_any = nearest_object(px, py, lx, ly, floor_lad)
    v_lr = on_right(px, nlx, margin=3.5, scale=2.0) * nl_any
    v_ll = on_left(px, nlx, margin=3.5, scale=2.0) * nl_any

    cx, cy, ca = obj_center(obs.child)
    v_top = smooth_lt(p_bot, 48.0, scale=4.0)
    v_cr = on_right(px, cx, margin=3.0, scale=2.5) * ca
    v_cl = on_left(px, cx, margin=3.0, scale=2.5) * ca

    # Directional monkey punching (face the monkey while punching!)
    mx, my, ma = obj_center(obs.monkeys)
    same_m = same_y(py, my, tol=22.0, scale=4.0) * ma
    v_mr = exists(same_m * smooth_between(mx - px, 0.0, 24.0, scale=3.5))
    v_ml = exists(same_m * smooth_between(px - mx, 0.5, 24.0, scale=3.5))

    # Separate thrown coconuts (duck/jump) from falling coconut (sidestep!)
    kx, ky, ka = obj_center(obs.thrown_coconuts)
    v_klow = exists(smooth_between(ky - py, -2.0, 14.0, scale=3.0) * smooth_lt(jnp.abs(px - kx), 18.0, scale=3.5) * ka)
    v_khi = exists(smooth_between(py - ky, 1.0, 14.0, scale=3.0) * smooth_lt(jnp.abs(px - kx), 18.0, scale=3.5) * ka)

    fkx, fky, fka = obj_center(obs.falling_coconut)
    f_abv = smooth_between(py - fky, 2.0, 46.0, scale=4.0) * fka
    v_fkr = f_abv * smooth_between(fkx - px, 0.0, 14.0, scale=2.5)
    v_fkl = f_abv * smooth_between(px - fkx, 0.5, 14.0, scale=2.5)
    v_fr = facing_right(ori)

    v0 = jnp.array([v_onl, v_lr, v_ll, v_top, v_cr, v_cl, v_mr, v_ml, v_klow, v_khi, v_fkr, v_fkl, v_fr], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, py / 210.0, (nlx - px) / 160.0, (nly - py) / 210.0, nl_any,
                   (cx - px) / 160.0, (cy - py) / 210.0, v_fr, fkx / 160.0, fky / 210.0, fka]),
        (mx - px) / 160.0, (my - py) / 210.0, ma,
        (kx - px) / 160.0, (ky - py) / 210.0, ka,
    ])
    return v0, cobs


def kangaroo_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    onl, lr, ll, top, cr, cl, mr, ml, klow, khi, fkr, fkl, fr = [v0[i] for i in range(13)]
    not_top = t_not(top)
    not_onl = t_not(onl)
    any_combat = jnp.maximum(jnp.maximum(jnp.maximum(mr, ml), jnp.maximum(klow, khi)), jnp.maximum(fkr, fkl))
    safe = t_not(any_combat)
    return jnp.array([
        onl * safe,
        lr * not_top * not_onl * safe,
        ll * not_top * not_onl * safe,
        top * cr * safe,
        top * cl * safe,
        mr,
        ml,
        klow * fr,
        klow * t_not(fr),
        khi,
        fkr,
        fkl,
    ], dtype=jnp.float32)


# ============================================================================
# 14. GRAVITAR (Shooters — 18 acts; gravity-safe hover + angular aiming!)
# ============================================================================
GRAVITAR_CLAUSES = [
    {"id": "gr_c0", "act": 2,  "act_name": "UP",        "head": "map_fly_planet(X)",   "text": "map_fly_planet(X) :- in_map, aim_aligned(P, Planet)."},
    {"id": "gr_c1", "act": 3,  "act_name": "RIGHT",     "head": "map_turn_cw(X)",      "text": "map_turn_cw(X) :- in_map, turn_cw_to(P, Planet)."},
    {"id": "gr_c2", "act": 4,  "act_name": "LEFT",      "head": "map_turn_ccw(X)",     "text": "map_turn_ccw(X) :- in_map, turn_ccw_to(P, Planet)."},
    {"id": "gr_c3", "act": 1,  "act_name": "FIRE",      "head": "combat_fire(X)",      "text": "combat_fire(X) :- in_combat, high_alt(P), aim_aligned(P, Enemy)."},
    {"id": "gr_c4", "act": 11, "act_name": "RIGHTFIRE", "head": "combat_cw_fire(X)",   "text": "combat_cw_fire(X) :- in_combat, high_alt(P), turn_cw_to(P, Enemy)."},
    {"id": "gr_c5", "act": 12, "act_name": "LEFTFIRE",  "head": "combat_ccw_fire(X)",  "text": "combat_ccw_fire(X) :- in_combat, high_alt(P), turn_ccw_to(P, Enemy)."},
    {"id": "gr_c6", "act": 10, "act_name": "UPFIRE",    "head": "combat_hover_up(X)",  "text": "combat_hover_up(X) :- in_combat, low_alt(P), pointing_up(P)."},
    {"id": "gr_c7", "act": 3,  "act_name": "RIGHT",     "head": "recover_cw_up(X)",    "text": "recover_cw_up(X) :- in_combat, low_alt(P), need_cw_to_up(P)."},
    {"id": "gr_c8", "act": 4,  "act_name": "LEFT",      "head": "recover_ccw_up(X)",   "text": "recover_ccw_up(X) :- in_combat, low_alt(P), need_ccw_to_up(P)."},
    {"id": "gr_c9", "act": 5,  "act_name": "DOWN",      "head": "shield_or_tractor(X)","text": "shield_or_tractor(X) :- in_combat, bullet_or_fuel_close(P)."},
]
GRAVITAR_ATOMS = [
    "in_map_mode(M)",
    "aim_aligned(P, T)",
    "turn_cw_to(P, T)",
    "turn_ccw_to(P, T)",
    "low_alt(P)",
    "pointing_up(P)",
    "need_cw_to_up(P)",
    "need_ccw_to_up(P)",
    "bullet_or_fuel_close(P)",
]


def gravitar_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.ship)
    ori = obs.ship.orientation.astype(jnp.float32)  # radians, -pi/2 = UP
    ux, uy = jnp.cos(ori), jnp.sin(ori)

    plx, ply, pla = obj_center(obs.planets)
    in_map = (jnp.sum(pla) > 0.5).astype(jnp.float32)

    ex, ey, ea = obj_center(obs.enemies)
    sx, sy, sa = obj_center(obs.saucer)
    ufx, ufy, ufa = obj_center(obs.ufo)
    rx, ry, ra = obj_center(obs.reactor_destination)

    cb_x = jnp.concatenate([ex, jnp.atleast_1d(sx), jnp.atleast_1d(ufx), jnp.atleast_1d(rx)])
    cb_y = jnp.concatenate([ey, jnp.atleast_1d(sy), jnp.atleast_1d(ufy), jnp.atleast_1d(ry)])
    cb_a = jnp.concatenate([ea, jnp.atleast_1d(sa), jnp.atleast_1d(ufa), jnp.atleast_1d(ra)])

    nplx, nply, _, npl_any = nearest_object(px, py, plx, ply, pla)
    ncbx, ncby, _, ncb_any = nearest_object(px, py, cb_x, cb_y, cb_a)

    tx = jnp.where(in_map > 0.5, nplx, ncbx)
    ty = jnp.where(in_map > 0.5, nply, ncby)
    t_any = jnp.where(in_map > 0.5, npl_any, ncb_any)

    aligned, cw, ccw, _ = angular_relations(px, py, ux, uy, tx, ty, align_cos=0.97)
    # Angular recovery toward UP (0, -1) so low-altitude thrust NEVER slams into the ground!
    up_al, up_cw, up_ccw, _ = angular_relations(px, py, ux, uy, px, py - 50.0, align_cos=0.72)

    v_low = smooth_gt(py, 118.0, scale=10.0)
    bx, by, ba = obj_center(obs.projectiles)
    fx, fy, fa = obj_center(obs.fuel_tanks)
    b_cl = exists(closeby(px, py, bx, by, rad=22.0, scale=4.0) * ba)
    f_cl = exists(closeby(px, py, fx, fy, rad=28.0, scale=5.0) * fa)
    v_sh = jnp.maximum(b_cl, f_cl)

    v0 = jnp.array([in_map, aligned * t_any, cw * t_any, ccw * t_any, v_low, up_al, up_cw, up_ccw, v_sh], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, py / 210.0, ux, uy, in_map, (tx - px) / 160.0, (ty - py) / 210.0,
                   t_any, obs.fuel.astype(jnp.float32) / 10000.0]),
        (ex - px) / 160.0, (ey - py) / 210.0, ea,
        (bx - px) / 160.0, (by - py) / 210.0, ba,
    ])
    return v0, cobs


def gravitar_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    imap, al, cw, ccw, low, up_al, up_cw, up_ccw, sh = [v0[i] for i in range(9)]
    icmb = t_not(imap)
    hi = t_not(low)
    return jnp.array([
        imap * al, imap * cw, imap * ccw,
        icmb * hi * al, icmb * hi * cw, icmb * hi * ccw,
        icmb * low * up_al, icmb * low * up_cw, icmb * low * up_ccw,
        icmb * sh,
    ], dtype=jnp.float32)


# ============================================================================
# 15. MONTEZUMA'S REVENGE (Maze & Sparse — 18 acts; skull jump + key + door!)
# ============================================================================
MONTEZUMA_CLAUSES = [
    {"id": "mz_c0",  "act": 5,  "act_name": "DOWN",      "head": "down_ladder(X)",      "text": "down_ladder(X) :- on_descent_ladder(P, L)."},
    {"id": "mz_c1",  "act": 2,  "act_name": "UP",        "head": "up_ladder(X)",        "text": "up_ladder(X) :- on_climb_ladder(P, L)."},
    {"id": "mz_c2",  "act": 0,  "act_name": "NOOP",      "head": "wait_for_skull(X)",   "text": "wait_for_skull(X) :- skull_approaching_gap(P, E)."},
    {"id": "mz_c3",  "act": 12, "act_name": "LEFTFIRE",  "head": "jump_left_skull(X)",  "text": "jump_left_skull(X) :- skull_jump_left(P, E)."},
    {"id": "mz_c4",  "act": 11, "act_name": "RIGHTFIRE", "head": "jump_right_skull(X)", "text": "jump_right_skull(X) :- skull_jump_right(P, E)."},
    {"id": "mz_c5",  "act": 11, "act_name": "RIGHTFIRE", "head": "jump_right_gap(X)",   "text": "jump_right_gap(X) :- right_rope_or_top_gap(P, R)."},
    {"id": "mz_c6",  "act": 12, "act_name": "LEFTFIRE",  "head": "jump_left_rope(X)",   "text": "jump_left_rope(X) :- has_key(P), left_rope_gap(P, R)."},
    {"id": "mz_c7",  "act": 12, "act_name": "LEFTFIRE",  "head": "jump_grab_key(X)",    "text": "jump_grab_key(X) :- key_present(K), key_jump_zone(P, K)."},
    {"id": "mz_c8",  "act": 4,  "act_name": "LEFT",      "head": "left_to_key(X)",      "text": "left_to_key(X) :- key_present(K), target_left(P), safe_path(P)."},
    {"id": "mz_c9",  "act": 3,  "act_name": "RIGHT",     "head": "right_to_key(X)",     "text": "right_to_key(X) :- key_present(K), target_right(P), safe_path(P)."},
    {"id": "mz_c10", "act": 3,  "act_name": "RIGHT",     "head": "right_to_door(X)",    "text": "right_to_door(X) :- has_key(P), goal_right(P), safe_path(P)."},
    {"id": "mz_c11", "act": 4,  "act_name": "LEFT",      "head": "left_to_door(X)",     "text": "left_to_door(X) :- has_key(P), goal_left(P), safe_path(P)."},
]
MONTEZUMA_ATOMS = [
    "key_present(K)",
    "on_descent_ladder(P, L)",
    "on_climb_ladder(P, L)",
    "skull_approaching_gap(P, E)",
    "skull_jump_left(P, E)",
    "skull_jump_right(P, E)",
    "right_rope_or_top_gap(P, R)",
    "left_rope_gap(P, R)",
    "key_jump_zone(P, K)",
    "target_left(P)",
    "target_right(P)",
    "goal_right(P)",
    "goal_left(P)",
]


def montezuma_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px, py, _, _ = squeeze_scalar_obj(obs.player)
    p_left = jnp.asarray(obs.player.x, dtype=jnp.float32).reshape(())
    p_bot = jnp.asarray(obs.player.y, dtype=jnp.float32).reshape(()) + jnp.asarray(obs.player.height, dtype=jnp.float32).reshape(())
    kx, ky, ka = obj_center(obs.items)
    lx, ly, la = obj_center(obs.ladders)
    rx, ry, ra = obj_center(obs.ropes)
    l_top = obs.ladders.y.astype(jnp.float32)
    l_bot = obs.ladders.y.astype(jnp.float32) + obs.ladders.height.astype(jnp.float32)
    dx, dy, da = obj_center(obs.doors)
    ex, ey, ea = obj_center(obs.enemies)
    e_left = obs.enemies.x.astype(jnp.float32)

    key_present = (jnp.sum(ka) > 0.5).astype(jnp.float32)
    has_key = 1.0 - key_present
    nkx, nky, _, _ = nearest_object(px, py, kx, ky, ka)
    ndx, ndy, _, _ = nearest_object(px, py, dx, dy, da)

    # Exact Room 4 vertical tiers (top floor b=93, mid platform b=136, bottom floor b=180; jump apex b=163 stays on_bot!)
    on_top = smooth_lt(p_bot, 105.0, scale=2.0)
    on_bot = smooth_gt(p_bot, 144.0, scale=2.5)
    on_mid = t_not(on_top) * t_not(on_bot)

    # Exact ladder alignment matching jax_montezumarevenge.py: |player_mid_x - ladder_mid_x| <= 4
    mid_l_mask = la * smooth_between(lx, 50.0, 105.0, scale=4.0)
    r_l_mask = la * smooth_gt(lx, 105.0, scale=4.0)
    l_l_mask = la * smooth_lt(lx, 42.0, scale=4.0)
    mlx, _, _, _ = nearest_object(px, py, lx, ly, mid_l_mask)
    rlx, _, _, _ = nearest_object(px, py, lx, ly, r_l_mask)
    llx, _, _, _ = nearest_object(px, py, lx, ly, l_l_mask)

    al_mid = exists(mid_l_mask * same_x(px, lx, tol=3.0, scale=0.6) * smooth_gt(p_bot, l_top - 6.0, scale=1.0) * smooth_lt(p_bot, l_bot + 5.0, scale=1.0))
    al_right = exists(r_l_mask * same_x(px, lx, tol=3.0, scale=0.6) * smooth_gt(p_bot, l_top - 6.0, scale=1.0) * smooth_lt(p_bot, l_bot + 5.0, scale=1.0))
    al_left = exists(l_l_mask * same_x(px, lx, tol=3.0, scale=0.6) * smooth_gt(p_bot, l_top - 6.0, scale=1.0) * smooth_lt(p_bot, l_bot + 5.0, scale=1.0))

    # Descent ladders: seeking key -> mid (until b>=134.5) & right (until b>=179); carrying key -> left (until b>=179)
    desc_key = jnp.maximum(
        al_mid * smooth_lt(p_bot, 134.5, scale=0.6),
        al_right * smooth_lt(p_bot, 179.0, scale=0.6),
    )
    desc_door = al_left * smooth_lt(p_bot, 179.0, scale=0.6)
    on_desc_l = key_present * desc_key + has_key * desc_door

    # Climb ladders: seeking key -> left (until b<=136.5); carrying key -> right (until b<=136.5) & mid (until b<=93.2)
    climb_key = al_left * smooth_gt(p_bot, 136.5, scale=0.6)
    climb_door = jnp.maximum(
        al_right * smooth_gt(p_bot, 136.5, scale=0.6),
        al_mid * smooth_gt(p_bot, 93.2, scale=0.4),
    )
    on_climb_l = key_present * climb_key + has_key * climb_door

    # Rope & top-floor gap jumps:
    # Going right (seeking key): jump right onto & off rope (rx - px in [-4.5, 14.0])
    # Returning on top (has_key): jump right across top-floor gap (px in [85.0, 93.0]) to right door platform!
    on_rope = exists(ra * same_x(px, rx, tol=4.5, scale=0.8)) * smooth_between(p_bot, 96.0, 145.0, scale=2.0)
    rope_r_jump = jnp.maximum(on_rope, exists(ra * smooth_between(rx - px, -1.0, 12.0, scale=1.0)) * on_mid) * key_present
    top_gap_jump = has_key * on_top * smooth_between(px, 85.0, 93.0, scale=1.0) * t_not(on_climb_l)
    right_gap = jnp.maximum(rope_r_jump, top_gap_jump)

    # Returning left (has_key): jump left from right platform onto rope & off rope onto conveyor!
    left_rope = has_key * jnp.maximum(on_rope, exists(ra * smooth_between(px - rx, 2.0, 17.0, scale=1.2)) * on_mid)

    # Skull jump & 1-beat wait timing (matches exact 20-frame jump arc clearance window dx in [11.5, 14.5]!)
    in_room_sk = ea * smooth_between(e_left, 10.0, 150.0, scale=2.0) * same_y(py, ey, tol=22.0, scale=3.0) * on_bot
    dx_sk_l = p_left - e_left
    dx_sk_r = e_left - p_left
    sk_jump_l = key_present * exists(in_room_sk * smooth_between(dx_sk_l, 11.5, 14.5, scale=0.5))
    sk_wait_l = key_present * exists(in_room_sk * smooth_between(dx_sk_l, 14.6, 18.6, scale=0.5))
    sk_jump_r = has_key * exists(in_room_sk * smooth_between(dx_sk_r, 10.5, 13.5, scale=0.5))
    sk_wait_r = has_key * exists(in_room_sk * smooth_between(dx_sk_r, 13.6, 18.0, scale=0.5))
    sk_wait = jnp.maximum(sk_wait_l, sk_wait_r)

    # Step 1 frame off left ladder (clears was_on_ladder & prev_is_fire), then jump left to grab key!
    on_left_lad_x = exists(l_l_mask * same_x(px, lx, tol=3.0, scale=0.6))
    key_jump = key_present * on_mid * smooth_lt(px, 45.0, scale=2.0) * t_not(on_left_lad_x) * smooth_between(px - nkx, -1.0, 5.5, scale=0.8)

    # Horizontal targets for key phase and door return phase
    mid_tx = jnp.where(px > 45.0, rlx, nkx)
    key_tx = on_top * mlx + on_mid * mid_tx + on_bot * llx
    v_tl = on_left(px, key_tx, margin=2.0, scale=1.0)
    v_tr = on_right(px, key_tx, margin=2.0, scale=1.0)

    # Return with key: left platform -> left ladder (llx) -> bottom -> right ladder (rlx) -> mid -> mid ladder (mlx) -> top -> right door (140)
    mid_door_tx = jnp.where(px < 45.0, llx, mlx)
    top_door_tx = jnp.float32(156.0)  # walk cleanly through right door at x=140 into Room 5
    door_tx = on_bot * rlx + on_mid * mid_door_tx + on_top * top_door_tx
    v_gl = on_left(px, door_tx, margin=2.0, scale=1.0)
    v_gr = on_right(px, door_tx, margin=2.0, scale=1.0)

    v0 = jnp.array([
        key_present, on_desc_l, on_climb_l, sk_wait, sk_jump_l, sk_jump_r,
        right_gap, left_rope, key_jump, v_tl, v_tr, v_gr, v_gl,
    ], dtype=jnp.float32)
    cobs = _pad_critic_obs([
        jnp.array([px / 160.0, py / 210.0, key_present, (nkx - px) / 160.0, (nky - py) / 210.0,
                   (ndx - px) / 160.0, (ndy - py) / 210.0, on_top, on_mid, on_bot]),
        (lx - px) / 160.0, (ly - py) / 210.0, la,
        (ex - px) / 160.0, (ey - py) / 210.0, ea,
    ])
    return v0, cobs


def montezuma_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    kp, descl, clmbl, skw, skjl, skjr, rgap, lrope, kjump, tl, tr, gr, gl = [v0[i] for i in range(13)]
    hk = t_not(kp)
    # Priority mask: vertical ladder / skull timing / gap jumps suppress horizontal walking
    special = jnp.maximum(
        jnp.maximum(jnp.maximum(descl, clmbl), jnp.maximum(skw, jnp.maximum(skjl, skjr))),
        jnp.maximum(jnp.maximum(rgap, lrope), kjump),
    )
    safe = t_not(special)
    return jnp.array([
        descl,
        clmbl,
        skw,
        skjl,
        skjr,
        rgap,
        lrope,
        kjump,
        kp * tl * safe,
        kp * tr * safe,
        hk * gr * safe,
        hk * gl * safe,
    ], dtype=jnp.float32)


def montezuma_progress_potential(state) -> jnp.ndarray:
    """Training-only Room 4 progress potential Phi(s) in [0, 7] for dense PPO shaping.
    Evaluation ALWAYS uses 100% unmodified sparse game score (+100 key, +300 door).
    """
    px = state.player_x.astype(jnp.float32) + 4.0
    p_bot = state.player_y.astype(jnp.float32) + 20.0 + 47.0  # matches obs_y space
    has_key = (state.inventory[0] > 0).astype(jnp.float32)
    room_done = (state.room_id != 4).astype(jnp.float32)
    on_top = (p_bot < 105.0).astype(jnp.float32)
    on_bot = (p_bot > 144.0).astype(jnp.float32)
    on_mid = (1.0 - on_top) * (1.0 - on_bot)

    # Key-seeking progress (0 -> 3.0)
    p_key_top = 0.3 * (1.0 - jnp.clip(jnp.abs(px - 80.0) / 80.0, 0.0, 1.0))
    p_key_mid_r = 0.5 + 0.7 * jnp.clip((px - 75.0) / 65.0, 0.0, 1.0)
    p_key_bot = 1.3 + 1.0 * jnp.clip((136.0 - px) / 115.0, 0.0, 1.0)
    p_key_mid_l = 2.4 + 0.5 * jnp.clip((35.0 - px) / 25.0, 0.0, 1.0)
    phi_seek = (
        on_top * p_key_top
        + on_mid * jnp.where(px > 45.0, p_key_mid_r, p_key_mid_l)
        + on_bot * p_key_bot
    )

    # Door-return progress after key (3.5 -> 6.5)
    p_ret_mid_l = 3.5 + 0.3 * jnp.clip((px - 10.0) / 16.0, 0.0, 1.0)
    p_ret_bot = 3.9 + 1.0 * jnp.clip((px - 20.0) / 120.0, 0.0, 1.0)
    p_ret_mid_r = 5.0 + 0.7 * jnp.clip((138.0 - px) / 60.0, 0.0, 1.0)
    p_ret_top = 5.8 + 0.8 * jnp.clip((px - 75.0) / 70.0, 0.0, 1.0)
    phi_ret = (
        on_mid * jnp.where(px < 45.0, p_ret_mid_l, p_ret_mid_r)
        + on_bot * p_ret_bot
        + on_top * p_ret_top
    )
    return jnp.where(room_done > 0.5, jnp.float32(7.5), jnp.where(has_key > 0.5, phi_ret, phi_seek))


# ============================================================================
# REGISTRY OF ALL 15 JAXTARI-15 GAMES
# ============================================================================
JAX15_SPECS: Dict[str, GameLogicSpec] = {
    "pong": GameLogicSpec(
        "pong", "Pong", "Paddle & Ball", 6, PONG_CLAUSES, PONG_ATOMS,
        pong_extract, pong_bodies, train_updates=65, rollout_len=128, eval_max_steps=4200,
        paper_ref={"jax_oc": 19.5, "jax_pixel": 20.9, "ale": 20.4, "ocatari": 20.5},
    ),
    "breakout": GameLogicSpec(
        "breakout", "Breakout", "Paddle & Ball", 4, BREAKOUT_CLAUSES, BREAKOUT_ATOMS,
        breakout_extract, breakout_bodies, train_updates=65, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 48.3, "jax_pixel": 429.0, "ale": 428.0, "ocatari": 72.4},
    ),
    "freeway": GameLogicSpec(
        "freeway", "Freeway", "Platformers", 3, FREEWAY_CLAUSES, FREEWAY_ATOMS,
        freeway_extract, freeway_bodies, train_updates=80, rollout_len=128, eval_max_steps=2100,
        paper_ref={"jax_oc": 24.4, "jax_pixel": 32.7, "ale": 33.1, "ocatari": 30.9},
    ),
    "skiing": GameLogicSpec(
        "skiing", "Skiing", "Sports", 3, SKIING_CLAUSES, SKIING_ATOMS,
        skiing_extract, skiing_bodies, train_updates=80, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": -17094.0, "jax_pixel": -29972.0, "ale": -18678.0, "ocatari": -29300.0},
    ),
    "enduro": GameLogicSpec(
        "enduro", "Enduro", "Sports", 9, ENDURO_CLAUSES, ENDURO_ATOMS,
        enduro_extract, enduro_bodies, train_updates=65, rollout_len=128, eval_max_steps=8000,
        paper_ref={"jax_oc": 1235.0, "jax_pixel": 1236.0, "ale": 1285.0},
    ),
    "phoenix": GameLogicSpec(
        "phoenix", "Phoenix", "Shooters", 8, PHOENIX_CLAUSES, PHOENIX_ATOMS,
        phoenix_extract, phoenix_bodies, train_updates=55, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 2360.0, "jax_pixel": 11419.0, "ale": 14515.0},
    ),
    "beamrider": GameLogicSpec(
        "beamrider", "Beamrider", "Shooters", 18, BEAMRIDER_CLAUSES, BEAMRIDER_ATOMS,
        beamrider_extract, beamrider_bodies, train_updates=45, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 1167.0, "jax_pixel": 1959.0, "ale": 2394.0},
    ),
    "asteroids": GameLogicSpec(
        "asteroids", "Asteroids", "Shooters", 14, ASTEROIDS_CLAUSES, ASTEROIDS_ATOMS,
        asteroids_extract, asteroids_bodies, train_updates=55, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 1776.0, "jax_pixel": 2719.0, "ale": 1674.0},
    ),
    "seaquest": GameLogicSpec(
        "seaquest", "Seaquest", "Shooters", 18, SEAQUEST_CLAUSES, SEAQUEST_ATOMS,
        seaquest_extract, seaquest_bodies, train_updates=60, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 1767.0, "jax_pixel": 2021.0, "ale": 1237.0, "ocatari": 898.0},
    ),
    "tennis": GameLogicSpec(
        "tennis", "Tennis", "Sports", 18, TENNIS_CLAUSES, TENNIS_ATOMS,
        tennis_extract, tennis_bodies, train_updates=65, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 7.6, "jax_pixel": 3.3, "ale": -16.9, "ocatari": -2.7},
    ),
    "mspacman": GameLogicSpec(
        "mspacman", "MsPacman", "Maze & Sparse", 9, MSPACMAN_CLAUSES, MSPACMAN_ATOMS,
        mspacman_extract, mspacman_bodies, train_updates=55, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 1270.0, "jax_pixel": 2406.0, "ale": 2325.0, "ocatari": 994.0},
    ),
    "frostbite": GameLogicSpec(
        "frostbite", "Frostbite", "Platformers", 18, FROSTBITE_CLAUSES, FROSTBITE_ATOMS,
        frostbite_extract, frostbite_bodies, train_updates=65, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 168.0, "jax_pixel": 1180.0, "ale": 1072.0, "ocatari": 247.0},
    ),
    "kangaroo": GameLogicSpec(
        "kangaroo", "Kangaroo", "Platformers", 18, KANGAROO_CLAUSES, KANGAROO_ATOMS,
        kangaroo_extract, kangaroo_bodies, train_updates=65, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 3250.0, "jax_pixel": 16124.0, "ale": 6659.0, "ocatari": 1290.0},
    ),
    "gravitar": GameLogicSpec(
        "gravitar", "Gravitar", "Shooters", 18, GRAVITAR_CLAUSES, GRAVITAR_ATOMS,
        gravitar_extract, gravitar_bodies, train_updates=45, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 397.0, "jax_pixel": 872.0, "ale": 1121.0},
    ),
    "montezumarevenge": GameLogicSpec(
        "montezumarevenge", "Montezuma's Revenge", "Maze & Sparse", 18, MONTEZUMA_CLAUSES, MONTEZUMA_ATOMS,
        montezuma_extract, montezuma_bodies, train_updates=50, rollout_len=128, eval_max_steps=2500,
        paper_ref={"jax_oc": 0.0, "jax_pixel": 67.1, "ale": 0.4, "ocatari": 0.0},
    ),
}

JAX15_ORDER = [
    "asteroids", "beamrider", "breakout", "enduro", "freeway",
    "frostbite", "gravitar", "kangaroo", "montezumarevenge", "mspacman",
    "phoenix", "pong", "seaquest", "skiing", "tennis",
]
