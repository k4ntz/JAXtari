#!/usr/bin/env python3
"""BlendRL-specific Strategic Logic Specs, Rich Object-Centric Reactive Features,
and Training-Only Crafted Reward Shaping Signals for JAXAtari-15.

Strictly enforces the BlendRL (Shindo et al., ICLR 2025) division of labor on
reactive combat/evasion environments (Kangaroo, Seaquest, Frostbite):
  - System 2 (pi_logic): High-level strategic planning ONLY (ladder climbing,
    oxygen & 6-diver rescue, igloo construction & safe floe navigation).
  - System 1 (pi_neural): Reactive control (monkey punching & coconut dodging,
    shark/sub firing & torpedo weaving, crab/clam/goose/bear evasion) over
    permutation-invariant sorted relational features extracted strictly from `obs`.
  - Symbolic Blender B_lambda(z): Routes weight beta(s) to pi_neural on reactive
    hazards/combat and (1 - beta(s)) to pi_logic during calm strategic planning.

ALL crafted reward signals are applied STRICTLY during training rollouts.
Evaluation ALWAYS runs on 100% unmodified sparse JAXAtari game scores.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp

from nudge_jax15.functors import (
    above,
    below,
    exists,
    facing_right,
    nearest_object,
    obj_center,
    on_left,
    on_right,
    same_x,
    same_y,
    smooth_between,
    smooth_gt,
    smooth_lt,
    t_not,
)
from nudge_jax15.game_specs import (
    FROSTBITE_ATOMS,
    FROSTBITE_CLAUSES,
    montezuma_progress_potential,
)


def _pad_vec(parts: List[jnp.ndarray], dim: int = 44) -> jnp.ndarray:
    flat = jnp.concatenate([jnp.ravel(p).astype(jnp.float32) for p in parts], axis=0)
    if flat.shape[0] >= dim:
        return flat[:dim]
    return jnp.pad(flat, (0, dim - flat.shape[0]))


def _nearest_masked(px, py, xs, ys, mask, y_weight: float = 1.0):
    """Return (dx, dy, dist, any_active, idx) of nearest entity with mask > 0.5."""
    valid = mask > 0.5
    dist = jnp.sqrt((xs - px) ** 2 + (y_weight * (ys - py)) ** 2 + 1e-6)
    dist = jnp.where(valid, dist, jnp.float32(1e6))
    idx = jnp.argmin(dist)
    any_act = jnp.any(valid).astype(jnp.float32)
    dx = jnp.where(any_act > 0.5, xs[idx] - px, jnp.float32(0.0))
    dy = jnp.where(any_act > 0.5, ys[idx] - py, jnp.float32(0.0))
    dmin = jnp.where(any_act > 0.5, dist[idx], jnp.float32(200.0))
    return dx, dy, dmin, any_act, idx


@dataclass
class BlendGameOverride:
    clauses: List[dict]
    atoms: List[str]
    extract_fn: Callable  # obs -> (v0, cobs, b_react)
    bodies_fn: Callable   # v0 -> (n_clauses,)
    blend_rules: dict
    train_updates: int
    n_envs: int = 64
    neural_hidden: int = 128
    warmup_frac: float = 0.28
    logic_lr: float = 0.008
    # Structural blender init [w_n_raw, w_l_raw, bias] before softplus
    init_blend_w: Tuple[float, float, float] = (2.4, 2.4, 0.0)


# ============================================================================
# 1. KANGAROO — Strategic Ladder Logic (5 clauses) + Reactive Punch/Dodge Neural
# ============================================================================
KG_BLEND_CLAUSES = [
    {"id": "kg_b0", "act": 2, "act_name": "UP",    "head": "up_ladder(X)",       "text": "up_ladder(X) :- on_climbable_ladder(P, L)."},
    {"id": "kg_b1", "act": 3, "act_name": "RIGHT", "head": "right_to_ladder(X)", "text": "right_to_ladder(X) :- on_right(P, L_floor), not_on_ladder(P, L)."},
    {"id": "kg_b2", "act": 4, "act_name": "LEFT",  "head": "left_to_ladder(X)",  "text": "left_to_ladder(X) :- on_left(P, L_floor), not_on_ladder(P, L)."},
    {"id": "kg_b3", "act": 3, "act_name": "RIGHT", "head": "right_to_child(X)",  "text": "right_to_child(X) :- on_top_floor(P), on_right(P, Child)."},
    {"id": "kg_b4", "act": 4, "act_name": "LEFT",  "head": "left_to_child(X)",   "text": "left_to_child(X) :- on_top_floor(P), on_left(P, Child)."},
]
KG_BLEND_ATOMS = [
    "on_climbable_ladder(P, L)",
    "ladder_right(P, L)",
    "ladder_left(P, L)",
    "on_top_floor(P)",
    "child_right(P, C)",
    "child_left(P, C)",
    "monkey_close_right(P, M)",
    "monkey_close_left(P, M)",
    "thrown_coco_close(P, K)",
    "falling_coco_close(P, FK)",
]


def kangaroo_blend_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    p_bot = obs.player.y.astype(jnp.float32) + obs.player.height.astype(jnp.float32)
    ori = obs.player.orientation.astype(jnp.float32)
    v_fr = facing_right(ori)

    # Ladders (strategic path to Joey)
    lx, ly, la = obj_center(obs.ladders)
    l_top = obs.ladders.y.astype(jnp.float32)
    l_bot = obs.ladders.y.astype(jnp.float32) + obs.ladders.height.astype(jnp.float32)

    # Exact JAXAtari ladder collision tolerance: player center must be within ~3px of ladder center to climb!
    vert_on_lad = la * smooth_gt(p_bot, l_top - 4.0, scale=2.0) * smooth_lt(p_bot, l_bot + 10.0, scale=2.5)
    v_onl = exists(vert_on_lad * same_x(px, lx, tol=2.8, scale=0.8))

    floor_lad = la * smooth_lt(l_top, p_bot - 6.0, scale=2.5) * smooth_gt(l_bot, p_bot - 14.0, scale=2.5)
    nlx, nly, _, nl_any = nearest_object(px, py, lx, ly, floor_lad)
    v_lr = on_right(px, nlx, margin=1.5, scale=1.2) * nl_any
    v_ll = on_left(px, nlx, margin=1.5, scale=1.2) * nl_any

    cx, cy, ca = obj_center(obs.child)
    v_top = smooth_lt(p_bot, 48.0, scale=4.0)
    v_cr = on_right(px, cx, margin=3.0, scale=2.5) * ca
    v_cl = on_left(px, cx, margin=3.0, scale=2.5) * ca

    # Monkeys (ignore unspawned pole monkeys at y < 22 or x >= 150)
    # Tight vertical floor matching (tol=14 vs 48px floor spacing) so ONLY same-floor monkeys trigger combat!
    mx, my, ma = obj_center(obs.monkeys)
    m_on_floor = ma * smooth_gt(my, 20.0, scale=3.0) * smooth_lt(mx, 148.0, scale=2.0)
    same_m = same_y(py, my, tol=14.0, scale=2.5) * m_on_floor
    v_mr = exists(same_m * smooth_between(mx - px, -2.0, 36.0, scale=3.0))
    v_ml = exists(same_m * smooth_between(px - mx, 2.0, 36.0, scale=3.0))

    # Thrown & falling coconuts (imminent-threat zone so pi_neural dodges/ducks/sidesteps cleanly!)
    kx, ky, ka = obj_center(obs.thrown_coconuts)
    v_kc = exists(same_y(py, ky, tol=14.0, scale=2.5) * smooth_lt(jnp.abs(px - kx), 26.0, scale=3.0) * ka)

    fkx, fky, fka = obj_center(obs.falling_coconut)
    # Earlier lookahead while on the floor (before stepping onto the ladder) so pi_neural can sidestep cleanly!
    fk_range = jnp.where(v_onl > 0.5, jnp.float32(42.0), jnp.float32(72.0))
    v_fkc = smooth_between(py - fky, 2.0, fk_range, scale=4.0) * smooth_lt(jnp.abs(px - fkx), 16.0, scale=2.5) * fka

    # Symbolic Blender trigger b_react(z): same-floor monkey close OR imminent coconut threat!
    b_react = jnp.clip(jnp.maximum(jnp.maximum(v_mr, v_ml), jnp.maximum(v_kc, v_fkc)), 0.0, 1.0)

    # Sorted permutation-invariant reactive features for System 1 (pi_neural)
    md_x, md_y, md_d, md_a, _ = _nearest_masked(px, py, mx, my, same_m, y_weight=2.0)
    ma_x, ma_y, _, ma_a, _ = _nearest_masked(px, py, mx, my, m_on_floor, y_weight=2.5)
    kd_x, kd_y, _, kd_a, _ = _nearest_masked(px, py, kx, ky, ka, y_weight=2.0)

    m_in_punch_r = (md_a * (md_x >= -2.0) * (md_x <= 26.0)).astype(jnp.float32)
    m_in_punch_l = (md_a * (md_x < -2.0) * (md_x >= -26.0)).astype(jnp.float32)
    k_low = (kd_a * (kd_y >= -2.0) * (kd_y <= 15.0) * (jnp.abs(kd_x) <= 24.0)).astype(jnp.float32)
    k_hi = (kd_a * (kd_y < -2.0) * (kd_y >= -16.0) * (jnp.abs(kd_x) <= 24.0)).astype(jnp.float32)

    v0 = jnp.array([v_onl, v_lr, v_ll, v_top, v_cr, v_cl, v_mr, v_ml, v_kc, v_fkc], dtype=jnp.float32)
    cobs = _pad_vec([
        jnp.array([
            px / 160.0, py / 210.0, p_bot / 210.0, v_fr, v_onl, v_top,
            (nlx - px) / 160.0, (nly - py) / 210.0, nl_any,
            (cx - px) / 160.0, (cy - py) / 210.0,
            md_x / 50.0, md_y / 30.0, md_d / 60.0, md_a, m_in_punch_r, m_in_punch_l,
            ma_x / 100.0, ma_y / 80.0, ma_a,
            kd_x / 50.0, kd_y / 30.0, kd_a, k_low, k_hi,
            (fkx - px) / 50.0, (fky - py) / 60.0, fka,
        ]),
        (mx - px) / 160.0, (my - py) / 210.0, m_on_floor,
    ], dim=44)
    return v0, cobs, b_react


def kangaroo_blend_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    onl, lr, ll, top, cr, cl = v0[0], v0[1], v0[2], v0[3], v0[4], v0[5]
    not_top = t_not(top)
    not_onl = t_not(onl)
    return jnp.array([
        onl,
        lr * not_top * not_onl,
        ll * not_top * not_onl,
        top * cr,
        top * cl,
    ], dtype=jnp.float32)


def _kangaroo_floor_ladder_potential(st) -> jnp.ndarray:
    """SCoBots non-Euclidean floor + distance-to-next-ladder potential Phi_kg(s) in [0, 4]."""
    px = st.player.x.astype(jnp.float32) + 4.0
    p_bot = st.player.y.astype(jnp.float32) + st.player.height.astype(jnp.float32)
    floor_idx = jnp.clip(jnp.floor((184.0 - p_bot) / 48.0), 0.0, 3.0)

    # Find ladder serving current floor from level.ladder_positions (N, 2) and sizes (N, 2)
    l_pos = st.level.ladder_positions.astype(jnp.float32)
    l_sz = st.level.ladder_sizes.astype(jnp.float32)
    l_valid = (l_sz[:, 1] > 1.0) & (l_pos[:, 0] > 1.0)
    l_cx = l_pos[:, 0] + 0.5 * l_sz[:, 0]
    l_top = l_pos[:, 1]
    l_bot = l_pos[:, 1] + l_sz[:, 1]
    on_curr_floor = l_valid & (l_top < p_bot - 6.0) & (l_bot > p_bot - 14.0)
    l_dist = jnp.where(on_curr_floor, jnp.abs(px - l_cx), jnp.float32(1e4))
    min_ld = jnp.min(l_dist)
    has_lad = jnp.any(on_curr_floor)

    child_x = st.level.child_position[0].astype(jnp.float32) + 4.0
    goal_dist = jnp.where(floor_idx >= 2.5, jnp.abs(px - child_x), jnp.where(has_lad, min_ld, jnp.float32(80.0)))
    sub_prog = jnp.clip(1.0 - goal_dist / 140.0, 0.0, 1.0)
    return floor_idx + sub_prog


def kangaroo_shaped_reward(st, ob, act, nst, nob, r_env, done) -> jnp.ndarray:
    """Training-only reward shaping for Kangaroo (eval uses 100% unmodified r_env)."""
    same_lvl = (nst.current_level == st.current_level) & (~done)
    phi_old = _kangaroo_floor_ladder_potential(st)
    phi_new = _kangaroo_floor_ladder_potential(nst)
    r_prog = jnp.where(same_lvl & (~nst.player.is_crashing), 14.0 * (phi_new - phi_old), jnp.float32(0.0))

    # Strong level completion bonus (reaching the Joey at top floor!)
    lvl_up = (nst.current_level > st.current_level) & (~done)
    r_lvl = jnp.where(lvl_up, jnp.float32(250.0), jnp.float32(0.0))

    # Extra combat credit when actually knocking out a monkey (+200 in r_env!)
    monkey_ko = (r_env >= 195.0) & (r_env <= 205.0)
    r_ko = jnp.where(monkey_ko, jnp.float32(120.0), jnp.float32(0.0))

    # Facing-punch alignment shaping ONLY when a same-floor monkey is within striking distance
    px, py, _ = obj_center(ob.player)
    mx, my, ma = obj_center(ob.monkeys)
    m_floor = (ma > 0.5) & (my > 20.0) & (mx < 148.0) & (jnp.abs(py - my) <= 14.0)
    m_right_near = jnp.any(m_floor & ((mx - px) >= 2.0) & ((mx - px) <= 28.0))
    m_left_near = jnp.any(m_floor & ((px - mx) >= 2.0) & ((px - mx) <= 28.0))
    punched_r = nst.player.punch_right.astype(jnp.bool_) & m_right_near
    punched_l = nst.player.punch_left.astype(jnp.bool_) & m_left_near
    r_punch = jnp.where(punched_r | punched_l, jnp.float32(6.0), jnp.float32(0.0))

    # Clean evasion bonus: reactive coconut threat cleared without crashing!
    fkx0, fky0, fka0 = obj_center(ob.falling_coconut)
    fkx1, fky1, fka1 = obj_center(nob.falling_coconut)
    px1, py1, _ = obj_center(nob.player)
    in_fk0 = (fka0 > 0.5) & ((py - fky0) > 2.0) & ((py - fky0) < 48.0) & (jnp.abs(px - fkx0) < 16.0)
    in_fk1 = (fka1 > 0.5) & ((py1 - fky1) > 2.0) & ((py1 - fky1) < 48.0) & (jnp.abs(px1 - fkx1) < 16.0)
    evaded_fk = in_fk0 & (~in_fk1) & (~nst.player.is_crashing) & (nst.lives >= st.lives)
    r_evade = jnp.where(evaded_fk, jnp.float32(18.0), jnp.float32(0.0))

    # Penalty on crashing / losing a life
    new_crash = nst.player.is_crashing.astype(jnp.bool_) & (~st.player.is_crashing.astype(jnp.bool_))
    lost_life = (nst.lives < st.lives)
    r_pen = jnp.where(new_crash | lost_life, jnp.float32(-120.0), jnp.float32(0.0))

    return jnp.where(done, jnp.float32(0.0), r_prog + r_lvl + r_ko + r_punch + r_evade + r_pen)


# ============================================================================
# 2. SEAQUEST — Strategic Oxygen & 6-Diver Logic (9 clauses) + Reactive Combat Neural
# ============================================================================
SQ_BLEND_CLAUSES = [
    {"id": "sq_b0", "act": 2, "act_name": "UP",    "head": "up_low_oxygen(X)",  "text": "up_low_oxygen(X) :- oxygen_low(O), has_diver(D), underwater(P)."},
    {"id": "sq_b1", "act": 2, "act_name": "UP",    "head": "up_full_divers(X)", "text": "up_full_divers(X) :- divers_full(D), underwater(P)."},
    {"id": "sq_b2", "act": 0, "act_name": "NOOP",  "head": "refill_surface(X)", "text": "refill_surface(X) :- at_surface(P), not_oxygen_full(O)."},
    {"id": "sq_b3", "act": 5, "act_name": "DOWN",  "head": "dive_surface(X)",   "text": "dive_surface(X) :- at_surface(P), oxygen_full(O)."},
    {"id": "sq_b4", "act": 2, "act_name": "UP",    "head": "diver_up(X)",       "text": "diver_up(X) :- diver_above(P, D), deep_enough(P), underwater(P)."},
    {"id": "sq_b5", "act": 5, "act_name": "DOWN",  "head": "diver_down(X)",     "text": "diver_down(X) :- diver_below(P, D), underwater(P)."},
    {"id": "sq_b6", "act": 4, "act_name": "LEFT",  "head": "diver_left(X)",     "text": "diver_left(X) :- diver_left(P, D), underwater(P)."},
    {"id": "sq_b7", "act": 3, "act_name": "RIGHT", "head": "diver_right(X)",    "text": "diver_right(X) :- diver_right(P, D), underwater(P)."},
    {"id": "sq_b8", "act": 5, "act_name": "DOWN",  "head": "patrol_mid(X)",     "text": "patrol_mid(X) :- no_diver(D), shallow_ocean(P)."},
]
SQ_BLEND_ATOMS = [
    "oxygen_low(O)",
    "oxygen_full(O)",
    "at_surface(P)",
    "deep_enough(P)",
    "divers_full(D)",
    "has_diver(D)",
    "diver_above(P, D)",
    "diver_below(P, D)",
    "diver_left(P, D)",
    "diver_right(P, D)",
    "enemy_in_lane(P, E)",
    "torpedo_or_enemy_close(P, T)",
]


def seaquest_blend_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    px, py, _ = obj_center(obs.player)
    raw_py = obs.player.y.astype(jnp.float32)
    ori = obs.player.orientation.astype(jnp.float32)
    v_fr = facing_right(ori)

    ex, ey, ea = obj_center(obs.enemies)
    dx, dy, da = obj_center(obs.divers)
    mx, my, ma = obj_center(obs.projectiles)

    ox = obs.oxygen_level.astype(jnp.float32)
    cdiv = obs.collected_divers.astype(jnp.float32)

    # Surface & oxygen states (surface early enough from bottom lane y=148 to never suffocate!)
    v_surf = smooth_lt(raw_py, 46.5, scale=0.35)
    v_deep = smooth_gt(raw_py, 60.0, scale=3.5)
    v_oxlow = smooth_lt(ox, 28.0, scale=2.5)
    v_oxemerg = smooth_lt(ox, 24.0, scale=2.0)
    v_oxfull = smooth_gt(ox, 58.0, scale=2.0)
    v_dfull = smooth_gt(cdiv, 5.5, scale=0.4)
    v_hasdiv = smooth_gt(cdiv, 0.5, scale=0.3)

    # Active divers (on screen): align vertically first, then sweep horizontally to rescue!
    d_on = da * smooth_between(dx, 4.0, 156.0, scale=2.0)
    ddx, ddy, _, d_any, _ = _nearest_masked(px, py, dx, dy, d_on, y_weight=1.3)
    d_same_y = smooth_lt(jnp.abs(ddy), 10.0, scale=2.5) * d_any
    v_dabv = smooth_lt(ddy, -7.0, scale=2.5) * d_any
    v_dbel = smooth_gt(ddy, 7.0, scale=2.5) * d_any
    v_dleft = smooth_lt(ddx, -5.0, scale=2.5) * d_same_y
    v_dright = smooth_gt(ddx, 5.0, scale=2.5) * d_same_y

    # Active enemies on screen (ignore surface sub at y < 52 when player is deep)
    e_on = ea * smooth_between(ex, 6.0, 154.0, scale=2.0) * smooth_gt(ey, 52.0, scale=2.0)
    m_on = ma * smooth_between(mx, 4.0, 156.0, scale=2.0)

    # Reactive combat triggers: enemy in horizontal firing lane OR enemy/torpedo close!
    e_same_lane = exists(e_on * smooth_lt(jnp.abs(ey - py), 16.0, scale=3.0))
    e_close = exists(e_on * smooth_lt(jnp.abs(ex - px), 46.0, scale=5.0) * smooth_lt(jnp.abs(ey - py), 24.0, scale=4.0))
    m_close = exists(m_on * smooth_lt(jnp.abs(mx - px), 58.0, scale=6.0) * smooth_lt(jnp.abs(my - py), 16.0, scale=3.5))
    v_thr = jnp.maximum(e_close, m_close)

    # Strategic override: Logic ALWAYS controls surface refill, full-6-diver surfacing, & critical O2!
    logic_override = jnp.maximum(v_surf, jnp.maximum(v_dfull, v_oxemerg * v_hasdiv))
    b_react = jnp.clip(jnp.maximum(e_same_lane, v_thr) * t_not(logic_override), 0.0, 1.0)

    # Sorted permutation-invariant relational features for System 1 (pi_neural)
    # 1. Nearest enemy on SAME horizontal lane (prime shooting target!)
    same_lane_mask = e_on * (jnp.abs(ey - py) <= 14.0).astype(jnp.float32)
    sl_dx, sl_dy, _, sl_a, _ = _nearest_masked(px, py, ex, ey, same_lane_mask, y_weight=2.0)
    sl_right = (sl_a * (sl_dx > 0.0)).astype(jnp.float32)
    sl_left = (sl_a * (sl_dx < 0.0)).astype(jnp.float32)

    # 2. Nearest enemy overall, above, and below
    e1_dx, e1_dy, e1_d, e1_a, e1_idx = _nearest_masked(px, py, ex, ey, e_on, y_weight=1.8)
    e_mask_2 = e_on * (jnp.arange(ex.shape[0]) != e1_idx).astype(jnp.float32)
    e2_dx, e2_dy, _, e2_a, _ = _nearest_masked(px, py, ex, ey, e_mask_2, y_weight=1.8)

    e_abv_mask = e_on * (ey < py - 10.0).astype(jnp.float32)
    ea_dx, ea_dy, _, ea_a, _ = _nearest_masked(px, py, ex, ey, e_abv_mask, y_weight=1.2)
    e_bel_mask = e_on * (ey > py + 10.0).astype(jnp.float32)
    eb_dx, eb_dy, _, eb_a, _ = _nearest_masked(px, py, ex, ey, e_bel_mask, y_weight=1.2)

    # 3. Nearest enemy torpedo (and whether it's on our exact lane!)
    m1_dx, m1_dy, _, m1_a, m1_idx = _nearest_masked(px, py, mx, my, m_on, y_weight=2.5)
    m_same_y = (m1_a * (jnp.abs(m1_dy) <= 10.0) * (jnp.abs(m1_dx) <= 65.0)).astype(jnp.float32)
    m_mask_2 = m_on * (jnp.arange(mx.shape[0]) != m1_idx).astype(jnp.float32)
    m2_dx, m2_dy, _, m2_a, _ = _nearest_masked(px, py, mx, my, m_mask_2, y_weight=2.5)

    v0 = jnp.array([
        v_oxlow, v_oxfull, v_surf, v_deep, v_dfull, v_hasdiv,
        v_dabv, v_dbel, v_dleft, v_dright, e_same_lane, v_thr,
    ], dtype=jnp.float32)

    cobs = _pad_vec([
        jnp.array([
            px / 160.0, py / 210.0, v_fr, ox / 64.0, cdiv / 6.0, v_oxlow, v_surf,
            sl_dx / 100.0, sl_dy / 20.0, sl_a, sl_right, sl_left,
            e1_dx / 100.0, e1_dy / 80.0, e1_d / 120.0, e1_a,
            e2_dx / 100.0, e2_dy / 80.0, e2_a,
            ea_dx / 100.0, ea_dy / 80.0, ea_a,
            eb_dx / 100.0, eb_dy / 80.0, eb_a,
            m1_dx / 80.0, m1_dy / 40.0, m1_a, m_same_y,
            m2_dx / 80.0, m2_dy / 40.0, m2_a,
            ddx / 100.0, ddy / 80.0, d_any,
            smooth_lt(px, 28.0, scale=4.0), smooth_gt(px, 132.0, scale=4.0),
            smooth_lt(py, 68.0, scale=4.0), smooth_gt(py, 142.0, scale=4.0),
        ]),
    ], dim=44)
    return v0, cobs, b_react


def seaquest_blend_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    oxl, oxf, surf, deep, dful, hasd, dabv, dbel, dleft, dright = [v0[i] for i in range(10)]
    und = t_not(surf)
    ox_ok = t_not(oxl * hasd)
    not_full = t_not(dful)
    has_any_d = jnp.maximum(jnp.maximum(dabv, dbel), jnp.maximum(dleft, dright))
    return jnp.array([
        oxl * hasd * und,                             # up_low_oxygen
        dful * und,                                   # up_full_divers
        surf * t_not(oxf),                            # refill_surface
        surf * oxf,                                   # dive_surface
        dabv * deep * und * ox_ok * not_full,         # diver_up
        dbel * und * ox_ok * not_full,                # diver_down
        dleft * und * ox_ok * not_full,               # diver_left
        dright * und * ox_ok * not_full,              # diver_right
        t_not(has_any_d) * und * ox_ok * not_full * t_not(deep) * 0.75,  # patrol_mid
    ], dtype=jnp.float32)


def seaquest_shaped_reward(st, ob, act, nst, nob, r_env, done) -> jnp.ndarray:
    """Training-only reward shaping for Seaquest (eval uses 100% unmodified r_env)."""
    alive = (~done) & (nst.lives >= st.lives)

    # 1. Diver pickup bonus (+40 per diver) & full 6-diver rescue bonus (+150)
    got_diver = (nst.divers_collected > st.divers_collected) & alive
    r_div = jnp.where(got_diver, jnp.float32(40.0), jnp.float32(0.0))
    got_rescue = (nst.successful_rescues > st.successful_rescues) & alive
    r_rescue = jnp.where(got_rescue, jnp.float32(150.0), jnp.float32(0.0))

    # 2. Diver approach potential (when < 6 divers and oxygen healthy)
    px0, py0, _ = obj_center(ob.player)
    dx0, dy0, da0 = obj_center(ob.divers)
    _, _, d0, any0, _ = _nearest_masked(px0, py0, dx0, dy0, da0, y_weight=1.0)
    px1, py1, _ = obj_center(nob.player)
    dx1, dy1, da1 = obj_center(nob.divers)
    _, _, d1, any1, _ = _nearest_masked(px1, py1, dx1, dy1, da1, y_weight=1.0)
    need_div = (st.divers_collected < 6) & (st.oxygen >= 20) & (any0 > 0.5) & (any1 > 0.5) & (~got_diver)
    r_dprog = jnp.where(alive & need_div, jnp.clip(1.6 * (d0 - d1) / 36.0, -2.0, 2.0), jnp.float32(0.0))

    # 3. Same-lane combat fire alignment nudge + extra enemy kill reinforcement
    ex, ey, ea = obj_center(ob.enemies)
    e_on = (ea > 0.5) & (ex > 8.0) & (ex < 152.0) & (ey > 52.0)
    m_dir = nst.player_missile_position[2].astype(jnp.float32)
    just_fired = (st.player_missile_position[2] == 0) & (nst.player_missile_position[2] != 0)
    aligned_ahead = jnp.any(e_on & (jnp.abs(ey - py0) <= 10.0) & ((ex - px0) * m_dir > 4.0))
    r_aim = jnp.where(alive & just_fired & aligned_ahead, jnp.float32(2.5), jnp.float32(0.0))
    r_kill = jnp.where(alive & (r_env >= 19.0) & (r_env <= 100.0), jnp.float32(10.0), jnp.float32(0.0))

    # 4. Safe surface oxygen refill bonus
    refilled = (nst.oxygen > st.oxygen + 12) & alive
    r_refill = jnp.where(refilled, jnp.float32(20.0), jnp.float32(0.0))

    # 5. Strong life-loss penalty (torpedoes, sharks, subs, suffocation, 0-diver surface)
    lost_life = (nst.lives < st.lives)
    r_pen = jnp.where(lost_life, jnp.float32(-90.0), jnp.float32(0.0))

    return jnp.where(done, jnp.float32(0.0), r_div + r_rescue + r_dprog + r_aim + r_kill + r_refill + r_pen)


# ============================================================================
# 3. FROSTBITE — Strategic Igloo Logic (11 clauses) + Reactive Enemy/Bear Neural
# ============================================================================
def frostbite_blend_extract(obs) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    bx = obs.bailey.x.astype(jnp.float32)
    px, py, _ = obj_center(obs.bailey)
    p_bot = obs.bailey.y.astype(jnp.float32) + obs.bailey.height.astype(jnp.float32)

    ix, _, ia = obj_center(obs.ice_grid)
    iy = obs.ice_grid.y.astype(jnp.float32)
    ivid = obs.ice_grid.visual_id.astype(jnp.int32)
    iw = obs.ice_grid.width.astype(jnp.float32)
    in_bounds = ia * smooth_between(ix, 20.0, 140.0, scale=4.0)
    is_white = (ivid == 0).astype(jnp.float32) * in_bounds

    ox, oy, oa = obj_center(obs.obstacles)
    o_ori = jnp.where(obs.obstacles.orientation < 180.0, jnp.float32(1.0), jnp.float32(-1.0))
    bear_x, bear_y, bear_a = obj_center(obs.bear)
    bear_ori = jnp.where(obs.bear.orientation < 180.0, jnp.float32(1.0), jnp.float32(-1.0))

    ig_done = smooth_gt(obs.igloo_progress.astype(jnp.float32), 15.5, scale=0.4)
    on_shore = smooth_lt(p_bot, 86.0, scale=3.0)
    on_bot = smooth_gt(p_bot, 166.0, scale=4.0)

    f_dir = jnp.where(obs.ice_grid.orientation < 180.0, jnp.float32(3.5), jnp.float32(-3.5))
    pred_ix = ix + f_dir
    below_row = smooth_between(iy - p_bot, 12.0, 32.0, scale=2.5)
    above_row = smooth_between(p_bot - iy, 18.0, 38.0, scale=2.5)
    x_safe = smooth_lt(jnp.abs(px - pred_ix), jnp.maximum(iw * 0.36, 6.5), scale=2.0)

    any_white_below = exists(is_white * smooth_gt(iy - p_bot, 10.0, scale=3.0))
    any_white_above = exists(is_white * smooth_gt(p_bot - iy, 16.0, scale=3.0))

    s_abv = jnp.maximum(exists(in_bounds * above_row * x_safe), smooth_between(p_bot, 86.0, 114.0, scale=3.0))
    s_bel = exists(in_bounds * below_row * x_safe)
    w_bel = jnp.maximum(exists(is_white * below_row * x_safe), any_white_below * s_bel)
    w_abv = jnp.maximum(exists(is_white * above_row * x_safe), any_white_above * s_abv * t_not(any_white_below))

    near_l = smooth_lt(px, 34.0, scale=5.0)
    near_r = smooth_gt(px, 126.0, scale=5.0)
    at_door = smooth_lt(jnp.abs(bx - 122.0), 3.0, scale=1.0)
    left_ig = smooth_lt(bx, 120.5, scale=1.5)

    # Reactive hazard triggers (true imminent enemy threats — keeps igloo building ultra-fast!):
    # 1. Crab / clam / snow goose / fish on Bailey's current row: close (<=20px) OR approaching (<=34px)
    same_row_o = same_y(py, oy, tol=14.0, scale=3.0) * oa
    o_toward = smooth_lt((ox - px) * o_ori, 2.0, scale=4.0)
    obs_same = exists(same_row_o * jnp.maximum(
        smooth_lt(jnp.abs(px - ox), 18.0, scale=3.0),
        smooth_lt(jnp.abs(px - ox), 34.0, scale=4.0) * o_toward,
    ))
    # 2. Polar bear chasing Bailey on shore (level 3+)
    bear_close = on_shore * bear_a * smooth_lt(jnp.abs(px - bear_x), 48.0, scale=5.0)

    obs_cl = jnp.maximum(obs_same, bear_close)
    b_react = jnp.clip(obs_cl, 0.0, 1.0)

    # Sorted relational features for System 1 (pi_neural):
    # Safe floe guidance on current & adjacent rows + clear-of-obstacle jump flags!
    curr_row = smooth_lt(jnp.abs(iy - p_bot), 10.0, scale=2.0)
    fl_cur_dx, _, _, fl_cur_a, _ = _nearest_masked(px, py, ix, iy, in_bounds * curr_row, y_weight=0.1)
    fl_bel_dx, _, _, fl_bel_a, _ = _nearest_masked(px, py, pred_ix, iy, in_bounds * below_row, y_weight=0.1)
    fl_abv_dx, _, _, fl_abv_a, _ = _nearest_masked(px, py, pred_ix, iy, in_bounds * above_row, y_weight=0.1)

    same_o_mask = oa * (jnp.abs(py - oy) <= 14.0).astype(jnp.float32)
    os_dx, os_dy, _, os_a, os_idx = _nearest_masked(px, py, ox, oy, same_o_mask, y_weight=2.0)
    os_ori = jnp.where(os_a > 0.5, o_ori[os_idx], jnp.float32(0.0))
    os_approaching = (os_a * ((os_dx * os_ori) < 0.0)).astype(jnp.float32)

    bel_o_mask = oa * ((oy - py) > 10.0).astype(jnp.float32) * ((oy - py) <= 36.0).astype(jnp.float32)
    ob_dx, _, _, ob_a, ob_idx = _nearest_masked(px, py, ox, oy, bel_o_mask, y_weight=1.0)
    ob_ori = jnp.where(ob_a > 0.5, o_ori[ob_idx], jnp.float32(0.0))

    abv_o_mask = oa * ((py - oy) > 10.0).astype(jnp.float32) * ((py - oy) <= 36.0).astype(jnp.float32)
    oa_dx, _, _, oa_a, oa_idx = _nearest_masked(px, py, ox, oy, abv_o_mask, y_weight=1.0)
    oa_ori = jnp.where(oa_a > 0.5, o_ori[oa_idx], jnp.float32(0.0))

    # Explicit safe-jump-clear flags: safe floe available AND no obstacle blocking landing x!
    safe_up_clear = s_abv * t_not(oa_a * smooth_lt(jnp.abs(oa_dx), 20.0, scale=3.0))
    safe_dn_clear = s_bel * t_not(ob_a * smooth_lt(jnp.abs(ob_dx), 20.0, scale=3.0))

    v0 = jnp.array([
        ig_done, on_shore, on_bot, w_bel, w_abv, s_abv, s_bel,
        near_l, near_r, obs_cl, at_door, left_ig,
    ], dtype=jnp.float32)

    cobs = _pad_vec([
        jnp.array([
            px / 160.0, py / 210.0, p_bot / 210.0, on_shore, on_bot,
            obs.igloo_progress.astype(jnp.float32) / 16.0,
            obs.temperature.astype(jnp.float32) / 45.0,
            ig_done, w_bel, w_abv, s_abv, s_bel, at_door, left_ig, near_l, near_r,
            fl_cur_dx / 40.0, fl_cur_a, fl_bel_dx / 80.0, fl_bel_a, fl_abv_dx / 80.0, fl_abv_a,
            safe_up_clear, safe_dn_clear,
            os_dx / 60.0, os_dy / 25.0, os_a, os_ori, os_approaching,
            ob_dx / 60.0, ob_a, ob_ori,
            oa_dx / 60.0, oa_a, oa_ori,
            (bear_x - px) / 100.0, bear_a, bear_ori, bear_close,
            obs_same,
        ]),
    ], dim=44)
    return v0, cobs, b_react


def frostbite_blend_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    from nudge_jax15.game_specs import frostbite_bodies
    return frostbite_bodies(v0)


def frostbite_shaped_reward(st, ob, act, nst, nob, r_env, done) -> jnp.ndarray:
    """Training-only reward shaping for Frostbite (eval uses 100% unmodified r_env)."""
    same_lvl = (nst.level == st.level) & (~done)
    alive = (~done) & (nst.remaining_lives >= st.remaining_lives)

    # 1. Igloo block construction progress, fire-reversal block-loss penalty, & level completion bonus
    ig_delta = nst.igloo_status.astype(jnp.float32) - st.igloo_status.astype(jnp.float32)
    ig_inc = jnp.maximum(ig_delta, 0.0)
    ig_dec = jnp.maximum(-ig_delta, 0.0)
    r_ig = jnp.where(same_lvl & alive, 4.5 * ig_inc - 16.0 * ig_dec, jnp.float32(0.0))
    r_lvl = jnp.where((nst.level > st.level) & alive, jnp.float32(90.0), jnp.float32(0.0))

    # 2. Bonus fish eaten reinforcement (+200 in r_env; extra +25 reinforces reactive snatching)
    ate_fish = (nst.number_of_fish_eaten > st.number_of_fish_eaten) & alive
    r_fish = jnp.where(ate_fish, jnp.float32(25.0), jnp.float32(0.0))

    # 3. Completed-igloo homing potential toward shore + igloo door (x=122, y=56)
    ig_ready = (st.igloo_status >= 16) & same_lvl & alive
    d_door_0 = (jnp.abs(st.bailey_x.astype(jnp.float32) - 122.0) + jnp.maximum(st.bailey_y.astype(jnp.float32) - 56.0, 0.0)) / 160.0
    d_door_1 = (jnp.abs(nst.bailey_x.astype(jnp.float32) - 122.0) + jnp.maximum(nst.bailey_y.astype(jnp.float32) - 56.0, 0.0)) / 160.0
    r_door = jnp.where(ig_ready, jnp.clip(4.0 * (d_door_0 - d_door_1), -2.0, 2.0), jnp.float32(0.0))

    # 4. Safe enemy-evasion bonus: active same-row enemy or shore bear cleared without losing a life!
    px0, py0, _ = obj_center(ob.bailey)
    ox0, oy0, oa0 = obj_center(ob.obstacles)
    px1, py1, _ = obj_center(nob.bailey)
    ox1, oy1, oa1 = obj_center(nob.obstacles)
    in_thr0 = jnp.any((oa0 > 0.5) & (jnp.abs(py0 - oy0) <= 14.0) & (jnp.abs(px0 - ox0) <= 30.0))
    in_thr1 = jnp.any((oa1 > 0.5) & (jnp.abs(py1 - oy1) <= 14.0) & (jnp.abs(px1 - ox1) <= 30.0))
    evaded = in_thr0 & (~in_thr1) & alive & (nst.bailey_sinking == 0)
    r_evade = jnp.where(evaded, jnp.float32(12.0), jnp.float32(0.0))

    # 5. Strong penalty on drowning, crab/clam/goose/bear collision, or freeze death
    lost_life = (nst.remaining_lives < st.remaining_lives)
    started_sink = (nst.bailey_sinking > 0) & (st.bailey_sinking == 0)
    r_pen = jnp.where(lost_life | started_sink, jnp.float32(-65.0), jnp.float32(0.0))

    return jnp.where(done, jnp.float32(0.0), r_ig + r_lvl + r_fish + r_door + r_evade + r_pen)


# ============================================================================
# 4. Registry of BlendRL Game Overrides & Unified Reward Shaping Dispatcher
# ============================================================================
BLEND_OVERRIDES: Dict[str, BlendGameOverride] = {
    "kangaroo": BlendGameOverride(
        clauses=KG_BLEND_CLAUSES,
        atoms=KG_BLEND_ATOMS,
        extract_fn=kangaroo_blend_extract,
        bodies_fn=kangaroo_blend_bodies,
        blend_rules={
            "react_indices": [6, 7, 8, 9],
            "neural_rule": "neural(X) :- monkey_close(P, M) ; coconut_close(P, K).",
            "logic_rule": "logic(X) :- nothing_around(P).",
            "role": "Neural: punching monkeys & dodging coconuts · Logic: pure ladder path to joey",
        },
        train_updates=105,
        n_envs=64,
        neural_hidden=128,
        warmup_frac=0.28,
        logic_lr=0.008,
        init_blend_w=(2.6, 2.6, 0.0),
    ),
    "seaquest": BlendGameOverride(
        clauses=SQ_BLEND_CLAUSES,
        atoms=SQ_BLEND_ATOMS,
        extract_fn=seaquest_blend_extract,
        bodies_fn=seaquest_blend_bodies,
        blend_rules={
            "react_indices": [10, 11],
            "neural_rule": "neural(X) :- (enemy_in_lane(P, E) ; torpedo_close(P, T)), not_ox_emergency(O).",
            "logic_rule": "logic(X) :- oxygen_emergency(O) ; divers_full(D) ; clear_diver_path(P).",
            "role": "Neural: shark/sub shooting & torpedo evasion · Logic: oxygen & 6-diver rescue",
        },
        train_updates=115,
        n_envs=64,
        neural_hidden=128,
        warmup_frac=0.28,
        logic_lr=0.04,
        init_blend_w=(2.6, 2.6, 0.0),
    ),
    "frostbite": BlendGameOverride(
        clauses=FROSTBITE_CLAUSES,
        atoms=FROSTBITE_ATOMS,
        extract_fn=frostbite_blend_extract,
        bodies_fn=frostbite_blend_bodies,
        blend_rules={
            "react_indices": [9],
            "neural_rule": "neural(X) :- enemy_close_row(P, O) ; bear_close_shore(P, B).",
            "logic_rule": "logic(X) :- floe_and_igloo_plan(P).",
            "role": "Neural: crab/clam/goose/bear evasion & fish grab · Logic: ice-floe building & igloo entry",
        },
        train_updates=105,
        n_envs=64,
        neural_hidden=128,
        warmup_frac=0.28,
        logic_lr=0.008,
        init_blend_w=(2.5, 2.5, 0.0),
    ),
}


def apply_training_reward_shaping(game_id: str, st, ob, act, nst, nob, r_env, done) -> jnp.ndarray:
    """Applies crafted training-only reward shaping (NEVER used during evaluation!)."""
    if game_id == "montezumarevenge":
        phi_old = montezuma_progress_potential(st)
        phi_new = montezuma_progress_potential(nst)
        lost_life = (nst.lives.reshape(()) < st.lives.reshape(())).astype(jnp.float32)
        return r_env + jnp.where(done, jnp.float32(0.0), 8.0 * (phi_new - phi_old) - 30.0 * lost_life)
    if game_id == "kangaroo":
        return r_env + kangaroo_shaped_reward(st, ob, act, nst, nob, r_env, done)
    if game_id == "seaquest":
        return r_env + seaquest_shaped_reward(st, ob, act, nst, nob, r_env, done)
    if game_id == "frostbite":
        return r_env + frostbite_shaped_reward(st, ob, act, nst, nob, r_env, done)
    return r_env
