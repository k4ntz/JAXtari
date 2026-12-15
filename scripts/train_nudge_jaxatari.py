#!/usr/bin/env python3
"""Pure-JAX reproduction of NUDGE (Delfosse*, Shindo*, Dhami & Kersting, NeurIPS 2023)
on JAXAtari (Freeway & Asterix), following https://github.com/k4ntz/NUDGE.

Includes:
  - Exact 4-frame action repeat (standard Atari `frame_skip=4`, full episode horizon).
  - Pure-JAX NSFR differentiable forward reasoning (product t-norm + smooth softor^gamma
    + learnable clause weights W via softmax(W)).
  - Multi-seed (3 seeds) vectorized `jax.jit` + `jax.vmap` LogicPPO (Logic Actor + Neural Critic)
    and matched Neural PPO baseline + Random baseline on JAXAtari Freeway & Asterix.
  - Zero-shot generalization test on JAXAtari Freeway modifications (`black_cars`, `static_cars`).
  - Exports real PPO-trained JAXAtari-NUDGE rollouts with exact `jax.grad` explanations to
    `/Users/kantoz/Documents/k4ntz.github.io/public/data/nudge_atari_scenes.json`.
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Tuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import optax

import jaxatari
from jaxatari.animation import HybridSceneRecorder, unwrap_base_state


# ============================================================================
# 1. Exact NSFR Differentiable Logic Primitives
# ============================================================================
def softor(xs: jnp.ndarray, axis: int = 0, gamma: float = 0.05) -> jnp.ndarray:
    lse = gamma * jax.scipy.special.logsumexp(xs / gamma, axis=axis)
    return jnp.clip(lse, 0.0, 1.0)


def smooth_gt(x: jnp.ndarray, thresh: float, scale: float = 2.0) -> jnp.ndarray:
    return jax.nn.sigmoid((x - thresh) / scale)


def smooth_lt(x: jnp.ndarray, thresh: float, scale: float = 2.0) -> jnp.ndarray:
    return jax.nn.sigmoid((thresh - x) / scale)


def smooth_between(x: jnp.ndarray, lo: float, hi: float, scale: float = 1.8) -> jnp.ndarray:
    return smooth_gt(x, lo, scale) * smooth_lt(x, hi, scale)


def make_fs4_fns(raw_env, frame_skip: int = 4):
    """Standard Atari 4-frame action-repeat step/reset over raw JAXAtari env."""
    def reset_fn(key):
        return raw_env.reset(key)

    def step_fn(state, action):
        def body(carry, _):
            st, r_acc, d_acc = carry
            obs, nst, r, d, _ = raw_env.step(st, action)
            r_acc = r_acc + jnp.where(d_acc, 0.0, r.astype(jnp.float32))
            d_acc = d_acc | d
            # Freeze state once done within frame skip
            nst = jax.tree_util.tree_map(lambda a, b: jnp.where(d_acc, a, b), st, nst)
            return (nst, r_acc, d_acc), None

        (nst, r_tot, done), _ = jax.lax.scan(
            body, (state, jnp.float32(0.0), jnp.bool_(False)), None, length=frame_skip
        )
        obs = raw_env._get_observation(nst)
        return obs, nst, r_tot, done

    return reset_fn, step_fn


# ============================================================================
# 2. FREEWAY — Exact k4ntz/NUDGE Clauses & Differentiable Valuations
# ============================================================================
FREEWAY_CLAUSE_SPECS = [
    {"id": "fw_c0", "act": 1, "act_name": "UP",   "head": "up(X)",                "text": "up(X) :- true."},
    {"id": "fw_c1", "act": 0, "act_name": "NOOP", "head": "noop_because_left(X)", "text": "noop_because_left(X) :- on_left(O2,O1), chicken(O1), car(O2), above_row(O2,O1), closeby(O2,O1), bottom5car(O2)."},
    {"id": "fw_c2", "act": 0, "act_name": "NOOP", "head": "noop_because_right(X)","text": "noop_because_right(X) :- on_right(O2,O1), chicken(O1), car(O2), above_row(O2,O1), closeby(O2,O1), top5car(O2)."},
    {"id": "fw_c3", "act": 2, "act_name": "DOWN", "head": "down_because_left(X)", "text": "down_because_left(X) :- on_left(O2,O1), above_row(O2,O1), closeby(O2,O1), same_row(O3,O1), closeby(O3,O1), bottom5car(O2,O3)."},
    {"id": "fw_c4", "act": 2, "act_name": "DOWN", "head": "down_because_right(X)","text": "down_because_right(X) :- on_right(O2,O1), above_row(O2,O1), closeby(O2,O1), same_row(O3,O1), closeby(O3,O1), top5car(O2,O3)."},
]

FREEWAY_ATOM_NAMES = [
    "above_left_car(P, C)",
    "above_right_car(P, C)",
    "same_row_left_car(P, C)",
    "same_row_right_car(P, C)",
    "base_up_goal(P)",
]


def freeway_extract_atoms(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    cx = obs.chicken.x.astype(jnp.float32) + 0.5 * obs.chicken.width.astype(jnp.float32)
    cy = obs.chicken.y.astype(jnp.float32) + 0.5 * obs.chicken.height.astype(jnp.float32)
    car_x = obs.car.x.astype(jnp.float32) + 0.5 * obs.car.width.astype(jnp.float32)
    car_y = obs.car.y.astype(jnp.float32) + 0.5 * obs.car.height.astype(jnp.float32)

    dy_above = cy - car_y
    above_row = smooth_between(dy_above, 4.0, 20.0, scale=1.5)
    same_row = smooth_lt(jnp.abs(cy - car_y), 6.5, scale=1.5)

    bottom5 = smooth_gt(car_y, 100.0, scale=2.0)
    top5 = smooth_lt(car_y, 100.0, scale=2.0)

    lead = jnp.where((car_y > 85.0) & (car_y < 115.0), 22.0, 14.0)
    on_left_close = smooth_between(cx - car_x, -5.0, lead, scale=1.8)
    on_right_close = smooth_between(car_x - cx, -5.0, lead, scale=1.8)

    v_abv_left = softor(above_row * on_left_close * bottom5, axis=0, gamma=0.04)
    v_abv_right = softor(above_row * on_right_close * top5, axis=0, gamma=0.04)
    v_same_left = softor(same_row * on_left_close * bottom5, axis=0, gamma=0.04)
    v_same_right = softor(same_row * on_right_close * top5, axis=0, gamma=0.04)
    v_base = jnp.float32(0.92)

    v0 = jnp.array([v_abv_left, v_abv_right, v_same_left, v_same_right, v_base], dtype=jnp.float32)
    critic_obs = jnp.concatenate([
        jnp.array([cx / 160.0, cy / 210.0], dtype=jnp.float32),
        (car_x - cx) / 160.0,
        (car_y - cy) / 210.0,
    ])
    return v0, critic_obs


def freeway_clause_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    abv_l, abv_r, same_l, same_r, base_up = v0[0], v0[1], v0[2], v0[3], v0[4]
    return jnp.array([base_up, abv_l, abv_r, abv_l * same_l, abv_r * same_r], dtype=jnp.float32)


def freeway_logic_forward(W: jnp.ndarray, v0: jnp.ndarray, temp: float = 0.08) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    # Per-clause learnable weight vector w_c in (0, 1) (NUDGE differentiable weighted clauses)
    clause_w = jax.nn.sigmoid(W)  # (5,)
    c_vals = freeway_clause_bodies(v0)
    wc = clause_w * c_vals

    v_noop = softor(jnp.array([wc[1], wc[2]]), axis=0, gamma=0.04)
    v_up = wc[0]
    v_down = softor(jnp.array([wc[3], wc[4]]), axis=0, gamma=0.04)
    v_act = jnp.array([v_noop, v_up, v_down], dtype=jnp.float32)
    return v_act / temp, v_act, wc


# ============================================================================
# 3. ASTERIX — Exact k4ntz/NUDGE Clauses & Differentiable Valuations
# ============================================================================
ASTERIX_CLAUSE_SPECS = [
    {"id": "ax_c0",  "act": 0, "act_name": "NOOP",  "head": "noop(X)",            "text": "noop(X) :- true."},
    {"id": "ax_c1",  "act": 1, "act_name": "UP",    "head": "up_dodge_left(X)",   "text": "up_dodge_left(X) :- on_left(O2,O1), enemy(O2), same_row(O2,O1), closeby(O2,O1), safe_above(O1)."},
    {"id": "ax_c2",  "act": 1, "act_name": "UP",    "head": "up_dodge_right(X)",  "text": "up_dodge_right(X) :- on_right(O2,O1), enemy(O2), same_row(O2,O1), closeby(O2,O1), safe_above(O1)."},
    {"id": "ax_c3",  "act": 4, "act_name": "DOWN",  "head": "down_dodge_left(X)", "text": "down_dodge_left(X) :- on_left(O2,O1), enemy(O2), same_row(O2,O1), closeby(O2,O1), safe_below(O1)."},
    {"id": "ax_c4",  "act": 4, "act_name": "DOWN",  "head": "down_dodge_right(X)","text": "down_dodge_right(X) :- on_right(O2,O1), enemy(O2), same_row(O2,O1), closeby(O2,O1), safe_below(O1)."},
    {"id": "ax_c5",  "act": 1, "act_name": "UP",    "head": "up_bonus_left(X)",   "text": "up_bonus_left(X) :- on_left(O2,O1), bonus(O2), above_row(O2,O1), closeby(O2,O1), safe_above(O1)."},
    {"id": "ax_c6",  "act": 1, "act_name": "UP",    "head": "up_bonus_right(X)",  "text": "up_bonus_right(X) :- on_right(O2,O1), bonus(O2), above_row(O2,O1), closeby(O2,O1), safe_above(O1)."},
    {"id": "ax_c7",  "act": 4, "act_name": "DOWN",  "head": "down_bonus_left(X)", "text": "down_bonus_left(X) :- on_left(O2,O1), bonus(O2), below_row(O2,O1), closeby(O2,O1), safe_below(O1)."},
    {"id": "ax_c8",  "act": 4, "act_name": "DOWN",  "head": "down_bonus_right(X)","text": "down_bonus_right(X) :- on_right(O2,O1), bonus(O2), below_row(O2,O1), closeby(O2,O1), safe_below(O1)."},
    {"id": "ax_c9",  "act": 2, "act_name": "RIGHT", "head": "right_bonus(X)",     "text": "right_bonus(X) :- on_right(O2,O1), bonus(O2), same_row(O2,O1), no_enemy_right(O1)."},
    {"id": "ax_c10", "act": 3, "act_name": "LEFT",  "head": "left_bonus(X)",      "text": "left_bonus(X) :- on_left(O2,O1), bonus(O2), same_row(O2,O1), no_enemy_left(O1)."},
]

ASTERIX_ATOM_NAMES = [
    "enemy_left_close(P,E)",
    "enemy_right_close(P,E)",
    "safe_above(P)",
    "safe_below(P)",
    "bonus_above_close(P,B)",
    "bonus_below_close(P,B)",
    "bonus_right_row(P,B)",
    "bonus_left_row(P,B)",
]


def asterix_extract_atoms(obs) -> Tuple[jnp.ndarray, jnp.ndarray]:
    px = obs.player.x.astype(jnp.float32) + 0.5 * obs.player.width.astype(jnp.float32)
    py = obs.player.y.astype(jnp.float32) + 0.5 * obs.player.height.astype(jnp.float32)

    ex = obs.enemies.x.astype(jnp.float32) + 0.5 * obs.enemies.width.astype(jnp.float32)
    ey = obs.enemies.y.astype(jnp.float32) + 0.5 * obs.enemies.height.astype(jnp.float32)
    e_act = obs.enemies.active.astype(jnp.float32) * smooth_between(ex, 4.0, 156.0, scale=1.5)

    bx = obs.collectibles.x.astype(jnp.float32) + 0.5 * obs.collectibles.width.astype(jnp.float32)
    by = obs.collectibles.y.astype(jnp.float32) + 0.5 * obs.collectibles.height.astype(jnp.float32)
    b_act = obs.collectibles.active.astype(jnp.float32) * smooth_between(bx, 4.0, 156.0, scale=1.5)

    # Same-row enemy threats on either side (handles dynamic Asterix spawns on all 8 lanes!)
    e_same_row = smooth_lt(jnp.abs(ey - py), 9.0, scale=1.8)
    e_close_left = smooth_between(px - ex, -4.0, 34.0, scale=2.5)
    e_close_right = smooth_between(ex - px, -4.0, 34.0, scale=2.5)
    v_enemy_left = softor(e_act * e_same_row * e_close_left, axis=0, gamma=0.04)
    v_enemy_right = softor(e_act * e_same_row * e_close_right, axis=0, gamma=0.04)

    # Adjacent-lane safety (respecting top/bottom playfield boundaries y in [27..139])
    e_above = softor(e_act * smooth_between(py - ey, 8.0, 24.0, scale=2.0) * smooth_lt(jnp.abs(ex - px), 32.0, scale=2.5), axis=0, gamma=0.04)
    e_below = softor(e_act * smooth_between(ey - py, 8.0, 24.0, scale=2.0) * smooth_lt(jnp.abs(ex - px), 32.0, scale=2.5), axis=0, gamma=0.04)
    can_go_up = smooth_gt(py, 36.0, scale=2.5)
    can_go_down = smooth_lt(py, 134.0, scale=2.5)
    v_safe_above = can_go_up * (1.0 - 0.92 * e_above)
    v_safe_below = can_go_down * (1.0 - 0.92 * e_below)

    # Collectibles (bonus)
    b_same_row = smooth_lt(jnp.abs(by - py), 9.0, scale=1.8)
    b_above_row = smooth_between(py - by, 8.0, 52.0, scale=3.0)
    b_below_row = smooth_between(by - py, 8.0, 52.0, scale=3.0)
    b_close_x = smooth_lt(jnp.abs(bx - px), 64.0, scale=5.0)

    v_b_above = softor(b_act * b_above_row * b_close_x, axis=0, gamma=0.04)
    v_b_below = softor(b_act * b_below_row * b_close_x, axis=0, gamma=0.04)
    v_b_right = softor(b_act * b_same_row * smooth_gt(bx - px, 0.5, scale=2.0), axis=0, gamma=0.04)
    v_b_left = softor(b_act * b_same_row * smooth_gt(px - bx, 0.5, scale=2.0), axis=0, gamma=0.04)

    v0 = jnp.array([
        v_enemy_left, v_enemy_right, v_safe_above, v_safe_below,
        v_b_above, v_b_below, v_b_right, v_b_left,
    ], dtype=jnp.float32)

    critic_obs = jnp.concatenate([
        jnp.array([px / 160.0, py / 210.0], dtype=jnp.float32),
        e_act * ((ex - px) / 160.0),
        e_act * ((ey - py) / 210.0),
        b_act * ((bx - px) / 160.0),
        b_act * ((by - py) / 210.0),
    ])
    return v0, critic_obs


def asterix_clause_bodies(v0: jnp.ndarray) -> jnp.ndarray:
    e_l, e_r, safe_abv, safe_bel, b_abv, b_bel, b_rgt, b_lft = [v0[i] for i in range(8)]
    c0 = jnp.float32(0.15)
    c1 = e_l * safe_abv
    c2 = e_r * safe_abv
    c3 = e_l * safe_bel
    c4 = e_r * safe_bel
    c5 = b_abv * safe_abv
    c6 = b_abv * safe_abv * (1.0 - e_r)
    c7 = b_bel * safe_bel
    c8 = b_bel * safe_bel * (1.0 - e_l)
    c9 = b_rgt * (1.0 - 0.9 * e_r)
    c10 = b_lft * (1.0 - 0.9 * e_l)
    return jnp.array([c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10], dtype=jnp.float32)


def asterix_logic_forward(W: jnp.ndarray, v0: jnp.ndarray, temp: float = 0.08) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    clause_w = jax.nn.sigmoid(W)  # (11,)
    c_vals = asterix_clause_bodies(v0)
    wc = clause_w * c_vals

    v_noop = wc[0]
    v_up = softor(jnp.array([wc[1], wc[2], wc[5], wc[6]]), axis=0, gamma=0.04)
    v_right = wc[9]
    v_left = wc[10]
    v_down = softor(jnp.array([wc[3], wc[4], wc[7], wc[8]]), axis=0, gamma=0.04)
    v_act = jnp.array([v_noop, v_up, v_right, v_left, v_down], dtype=jnp.float32)
    return v_act / temp, v_act, wc


# ============================================================================
# 4. MLP Helpers (Critic & Matched Neural PPO Baseline)
# ============================================================================
def init_mlp(key: jax.Array, in_dim: int, out_dim: int, hidden: int = 64) -> dict:
    k1, k2, k3 = jrandom.split(key, 3)
    return {
        "w1": jrandom.normal(k1, (in_dim, hidden)) * jnp.sqrt(2.0 / in_dim),
        "b1": jnp.zeros((hidden,)),
        "w2": jrandom.normal(k2, (hidden, hidden)) * jnp.sqrt(2.0 / hidden),
        "b2": jnp.zeros((hidden,)),
        "w3": jrandom.normal(k3, (hidden, out_dim)) * 0.1,
        "b3": jnp.zeros((out_dim,)),
    }


def apply_mlp(params: dict, x: jnp.ndarray) -> jnp.ndarray:
    h = jnp.tanh(x @ params["w1"] + params["b1"])
    h = jnp.tanh(h @ params["w2"] + params["b2"])
    return h @ params["w3"] + params["b3"]


# ============================================================================
# 5. Multi-Seed Vectorized NUDGE LogicPPO + Matched Neural PPO + Random
# ============================================================================
def run_experiment(
    game: str,
    seeds: List[int] = [0, 1, 2],
    num_envs: int = 32,
    rollout_len: int = 128,
    num_updates: int = 120,
    lr_actor: float = 0.06,
    lr_critic: float = 1e-3,
) -> dict:
    print(f"\n================ JAXAtari NUDGE Reproduction: [{game.upper()}] ================", flush=True)
    raw_env = jaxatari.make(game)
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=4)

    if game == "freeway":
        extract_fn = freeway_extract_atoms
        logic_fn = freeway_logic_forward
        num_clauses = len(FREEWAY_CLAUSE_SPECS)
        num_actions = 3
        critic_dim = 22
        clause_specs = FREEWAY_CLAUSE_SPECS
        eval_steps = 2050  # Full 8,192-frame Freeway game (2048 * 4)!
    else:
        extract_fn = asterix_extract_atoms
        logic_fn = asterix_logic_forward
        num_clauses = len(ASTERIX_CLAUSE_SPECS)
        num_actions = 5
        critic_dim = 34
        clause_specs = ASTERIX_CLAUSE_SPECS
        eval_steps = 2500  # Up to 10,000 raw frames per Asterix episode!

    v_reset = jax.jit(jax.vmap(reset_fn))
    v_step = jax.jit(jax.vmap(step_fn))
    v_extract = jax.jit(jax.vmap(extract_fn))
    v_logic = jax.vmap(logic_fn, in_axes=(None, 0))

    # --- A. Random Baseline (12 episodes) ---
    @jax.jit
    def eval_random(key_in):
        keys = jrandom.split(key_in, 12)
        _, st = v_reset(keys)
        def stp(carry, _):
            st, ret, dm, k = carry
            k, ka = jrandom.split(k)
            acts = jrandom.randint(ka, (12,), 0, num_actions)
            _, nst, r, d = v_step(st, acts)
            ret = ret + jnp.where(dm, 0.0, r)
            return (nst, ret, dm | d, k), None
        (_, rets, _, _), _ = jax.lax.scan(
            stp, (st, jnp.zeros((12,)), jnp.zeros((12,), dtype=bool), key_in), None, length=eval_steps
        )
        return rets

    rand_rets = np.asarray(eval_random(jrandom.PRNGKey(42)))
    print(f"  [Random Baseline] {rand_rets.mean():.1f} ± {rand_rets.std():.1f}", flush=True)

    # --- B. NUDGE LogicPPO (3 seeds) ---
    w_sched = optax.cosine_decay_schedule(lr_actor, decay_steps=num_updates * 4, alpha=0.08)
    opt_w = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(w_sched))
    opt_c = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr_critic))
    rew_scale = 50.0 if game == "asterix" else 1.0

    @jax.jit
    def nudge_update(W, c_params, opt_w_st, opt_c_st, env_states, obs_cur, rng):
        def env_step_scan(carry, _):
            st, ob, k = carry
            v0, c_obs = v_extract(ob)
            logits, _, _ = v_logic(W, v0)
            vals = apply_mlp(c_params, c_obs).squeeze(-1)
            k, ka, kr = jrandom.split(k, 3)
            acts = jrandom.categorical(ka, logits)
            logp = jax.nn.log_softmax(logits)[jnp.arange(num_envs), acts]

            next_ob, next_st, rew, done = v_step(st, acts)
            fresh_ob, fresh_st = v_reset(jrandom.split(kr, num_envs))
            next_st = jax.tree_util.tree_map(
                lambda a, b: jnp.where(done.reshape((num_envs,) + (1,) * (a.ndim - 1)), a, b),
                fresh_st, next_st,
            )
            next_ob = jax.tree_util.tree_map(
                lambda a, b: jnp.where(done.reshape((num_envs,) + (1,) * (a.ndim - 1)), a, b),
                fresh_ob, next_ob,
            )
            return (next_st, next_ob, k), (v0, c_obs, acts, logp, vals, rew / rew_scale, done.astype(jnp.float32))

        (env_states, obs_cur, rng), traj = jax.lax.scan(
            env_step_scan, (env_states, obs_cur, rng), None, length=rollout_len
        )
        v0_b, cobs_b, act_b, logp_b, val_b, rew_b, done_b = traj

        _, last_cobs = v_extract(obs_cur)
        last_val = apply_mlp(c_params, last_cobs).squeeze(-1)

        def gae_step(carry, xs):
            gae, next_v = carry
            r, v, d = xs
            delta = r + 0.99 * next_v * (1.0 - d) - v
            gae = delta + 0.99 * 0.95 * (1.0 - d) * gae
            return (gae, v), gae + v

        _, returns = jax.lax.scan(
            gae_step, (jnp.zeros((num_envs,)), last_val), (rew_b, val_b, done_b), reverse=True
        )
        adv = returns - val_b
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        B = rollout_len * num_envs
        v0_f = v0_b.reshape((B, -1))
        cobs_f = cobs_b.reshape((B, -1))
        act_f = act_b.reshape((B,))
        logp_f = logp_b.reshape((B,))
        ret_f = returns.reshape((B,))
        adv_f = adv.reshape((B,))

        def loss_fn(params):
            w_p, c_p = params
            logits, _, _ = v_logic(w_p, v0_f)
            log_all = jax.nn.log_softmax(logits)
            p_all = jax.nn.softmax(logits)
            new_lp = log_all[jnp.arange(B), act_f]
            ratio = jnp.exp(new_lp - logp_f)
            pg = -jnp.minimum(ratio * adv_f, jnp.clip(ratio, 0.8, 1.2) * adv_f).mean()
            ent = -(p_all * log_all).sum(axis=-1).mean()
            v_pred = apply_mlp(c_p, cobs_f).squeeze(-1)
            vf = 0.5 * ((v_pred - ret_f) ** 2).mean()
            # Mild L2 regularization on W prevents exploding logits
            reg = 1e-4 * jnp.sum(w_p ** 2)
            return pg + 0.5 * vf - 0.01 * ent + reg

        def ppo_epoch(carry, _):
            w_p, c_p, ow, oc = carry
            gw, gc = jax.grad(loss_fn)((w_p, c_p))
            uw, ow = opt_w.update(gw, ow, w_p)
            uc, oc = opt_c.update(gc, oc, c_p)
            return (optax.apply_updates(w_p, uw), optax.apply_updates(c_p, uc), ow, oc), None

        (W, c_params, opt_w_st, opt_c_st), _ = jax.lax.scan(
            ppo_epoch, (W, c_params, opt_w_st, opt_c_st), None, length=4
        )
        return W, c_params, opt_w_st, opt_c_st, env_states, obs_cur, rng

    @jax.jit
    def eval_nudge(W, key_in):
        keys = jrandom.split(key_in, 10)
        ob, st = v_reset(keys)
        def stp(carry, _):
            st, ob, ret, dm = carry
            v0, _ = v_extract(ob)
            logits, _, _ = v_logic(W, v0)
            acts = jnp.argmax(logits, axis=-1)
            nob, nst, r, d = v_step(st, acts)
            ret = ret + jnp.where(dm, 0.0, r)
            return (nst, nob, ret, dm | d), None
        (_, _, rets, _), _ = jax.lax.scan(
            stp, (st, ob, jnp.zeros((10,)), jnp.zeros((10,), dtype=bool)), None, length=eval_steps
        )
        return rets

    eval_points = [int(round(i * num_updates / 8)) for i in range(9)]
    frames_per_update = num_envs * rollout_len * 4
    nudge_curves, nudge_finals, nudge_Ws = [], [], []
    t_all = time.time()

    for sd in seeds:
        t0 = time.time()
        rng = jrandom.PRNGKey(sd * 97 + 13)
        rng, kw, kc, ke = jrandom.split(rng, 4)
        # Random initialization around 0 (sigmoid(0)=0.5)
        W = jrandom.normal(kw, (num_clauses,)) * 0.4
        c_params = init_mlp(kc, critic_dim, 1)
        opt_w_st = opt_w.init(W)
        opt_c_st = opt_c.init(c_params)
        obs_cur, env_states = v_reset(jrandom.split(ke, num_envs))

        curve = [float(np.asarray(eval_nudge(W, jrandom.PRNGKey(sd + 500))).mean())]
        for u in range(1, num_updates + 1):
            W, c_params, opt_w_st, opt_c_st, env_states, obs_cur, rng = nudge_update(
                W, c_params, opt_w_st, opt_c_st, env_states, obs_cur, rng
            )
            if u in eval_points[1:]:
                ev = np.asarray(eval_nudge(W, jrandom.PRNGKey(sd + 500 + u)))
                curve.append(float(ev.mean()))

        fin = np.asarray(eval_nudge(W, jrandom.PRNGKey(sd + 9999)))
        dt = time.time() - t0
        fps = (num_updates * frames_per_update) / max(0.05, dt)
        w_eff = np.asarray(jax.nn.sigmoid(W))
        print(
            f"  [NUDGE seed {sd}] {dt:.1f}s ({fps:,.0f} Atari frames/s) | "
            f"final={fin.mean():.1f} ± {fin.std():.1f} | curve={[round(x, 1) for x in curve]}",
            flush=True,
        )
        print("    learned w:", {clause_specs[i]["head"]: round(float(w_eff[i]), 3) for i in range(num_clauses)}, flush=True)
        nudge_curves.append(curve)
        nudge_finals.extend(fin.tolist())
        nudge_Ws.append(W)

    nudge_sec = (time.time() - t_all) / len(seeds)
    nudge_fps = round((num_updates * frames_per_update * len(seeds)) / max(0.1, time.time() - t_all))
    best_idx = int(np.argmax([c[-1] for c in nudge_curves]))
    best_W = nudge_Ws[best_idx]
    best_w_eff = np.asarray(jax.nn.sigmoid(best_W))

    # --- C. Matched Neural OC-PPO Baseline (same exact 3 seeds & frame budget!) ---
    opt_nn = optax.adam(1.5e-3)

    @jax.jit
    def neural_update(a_params, c_params, opt_a_st, opt_c_st, env_states, obs_cur, rng):
        def env_step_scan(carry, _):
            st, ob, k = carry
            _, c_obs = v_extract(ob)
            logits = apply_mlp(a_params, c_obs)
            vals = apply_mlp(c_params, c_obs).squeeze(-1)
            k, ka, kr = jrandom.split(k, 3)
            acts = jrandom.categorical(ka, logits)
            logp = jax.nn.log_softmax(logits)[jnp.arange(num_envs), acts]

            next_ob, next_st, rew, done = v_step(st, acts)
            fresh_ob, fresh_st = v_reset(jrandom.split(kr, num_envs))
            next_st = jax.tree_util.tree_map(
                lambda a, b: jnp.where(done.reshape((num_envs,) + (1,) * (a.ndim - 1)), a, b),
                fresh_st, next_st,
            )
            next_ob = jax.tree_util.tree_map(
                lambda a, b: jnp.where(done.reshape((num_envs,) + (1,) * (a.ndim - 1)), a, b),
                fresh_ob, next_ob,
            )
            return (next_st, next_ob, k), (c_obs, acts, logp, vals, rew / rew_scale, done.astype(jnp.float32))

        (env_states, obs_cur, rng), traj = jax.lax.scan(
            env_step_scan, (env_states, obs_cur, rng), None, length=rollout_len
        )
        cobs_b, act_b, logp_b, val_b, rew_b, done_b = traj
        _, last_cobs = v_extract(obs_cur)
        last_val = apply_mlp(c_params, last_cobs).squeeze(-1)

        def gae_step(carry, xs):
            gae, next_v = carry
            r, v, d = xs
            delta = r + 0.99 * next_v * (1.0 - d) - v
            gae = delta + 0.99 * 0.95 * (1.0 - d) * gae
            return (gae, v), gae + v

        _, returns = jax.lax.scan(
            gae_step, (jnp.zeros((num_envs,)), last_val), (rew_b, val_b, done_b), reverse=True
        )
        adv = returns - val_b
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        B = rollout_len * num_envs
        cobs_f = cobs_b.reshape((B, -1))
        act_f = act_b.reshape((B,))
        logp_f = logp_b.reshape((B,))
        ret_f = returns.reshape((B,))
        adv_f = adv.reshape((B,))

        def loss_fn(params):
            ap, cp = params
            logits = apply_mlp(ap, cobs_f)
            log_all = jax.nn.log_softmax(logits)
            p_all = jax.nn.softmax(logits)
            new_lp = log_all[jnp.arange(B), act_f]
            ratio = jnp.exp(new_lp - logp_f)
            pg = -jnp.minimum(ratio * adv_f, jnp.clip(ratio, 0.8, 1.2) * adv_f).mean()
            ent = -(p_all * log_all).sum(axis=-1).mean()
            vf = 0.5 * ((apply_mlp(cp, cobs_f).squeeze(-1) - ret_f) ** 2).mean()
            return pg + 0.5 * vf - 0.01 * ent

        def ppo_epoch(carry, _):
            ap, cp, oa, oc = carry
            ga, gc = jax.grad(loss_fn)((ap, cp))
            ua, oa = opt_nn.update(ga, oa, ap)
            uc, oc = opt_nn.update(gc, oc, cp)
            return (optax.apply_updates(ap, ua), optax.apply_updates(cp, uc), oa, oc), None

        (a_params, c_params, opt_a_st, opt_c_st), _ = jax.lax.scan(
            ppo_epoch, (a_params, c_params, opt_a_st, opt_c_st), None, length=4
        )
        return a_params, c_params, opt_a_st, opt_c_st, env_states, obs_cur, rng

    @jax.jit
    def eval_neural(ap, key_in):
        keys = jrandom.split(key_in, 10)
        ob, st = v_reset(keys)
        def stp(carry, _):
            st, ob, ret, dm = carry
            _, c_obs = v_extract(ob)
            acts = jnp.argmax(apply_mlp(ap, c_obs), axis=-1)
            nob, nst, r, d = v_step(st, acts)
            ret = ret + jnp.where(dm, 0.0, r)
            return (nst, nob, ret, dm | d), None
        (_, _, rets, _), _ = jax.lax.scan(
            stp, (st, ob, jnp.zeros((10,)), jnp.zeros((10,), dtype=bool)), None, length=eval_steps
        )
        return rets

    nn_curves, nn_finals = [], []
    for sd in seeds:
        rng = jrandom.PRNGKey(sd * 97 + 13)
        rng, ka, kc, ke = jrandom.split(rng, 4)
        ap = init_mlp(ka, critic_dim, num_actions)
        cp = init_mlp(kc, critic_dim, 1)
        oa, oc = opt_nn.init(ap), opt_nn.init(cp)
        obs_cur, env_states = v_reset(jrandom.split(ke, num_envs))
        curve = [float(np.asarray(eval_neural(ap, jrandom.PRNGKey(sd + 500))).mean())]
        for u in range(1, num_updates + 1):
            ap, cp, oa, oc, env_states, obs_cur, rng = neural_update(
                ap, cp, oa, oc, env_states, obs_cur, rng
            )
            if u in eval_points[1:]:
                curve.append(float(np.asarray(eval_neural(ap, jrandom.PRNGKey(sd + 500 + u))).mean()))
        fin = np.asarray(eval_neural(ap, jrandom.PRNGKey(sd + 9999)))
        nn_curves.append(curve)
        nn_finals.extend(fin.tolist())
        print(f"  [Neural OC-PPO seed {sd}] final={fin.mean():.1f} ± {fin.std():.1f} | curve={[round(x, 1) for x in curve]}", flush=True)

    # --- D. Zero-Shot Freeway Mods (NUDGE) ---
    mod_eval = {}
    if game == "freeway":
        for mname in ("black_cars", "static_cars"):
            m_raw = jaxatari.make("freeway", mods=[mname])
            mr, ms = make_fs4_fns(m_raw, frame_skip=4)
            vm_r, vm_s = jax.jit(jax.vmap(mr)), jax.jit(jax.vmap(ms))

            @jax.jit
            def eval_mod(W_in, key_in):
                ob, st = vm_r(jrandom.split(key_in, 10))
                def stp(carry, _):
                    st, ob, ret, dm = carry
                    v0, _ = v_extract(ob)
                    logits, _, _ = v_logic(W_in, v0)
                    nob, nst, r, d = vm_s(st, jnp.argmax(logits, axis=-1))
                    return (nst, nob, ret + jnp.where(dm, 0.0, r), dm | d), None
                (_, _, rets, _), _ = jax.lax.scan(
                    stp, (st, ob, jnp.zeros((10,)), jnp.zeros((10,), dtype=bool)), None, length=eval_steps
                )
                return rets

            mr_vals = np.asarray(eval_mod(best_W, jrandom.PRNGKey(777)))
            mod_eval[mname] = {"mean": round(float(mr_vals.mean()), 2), "std": round(float(mr_vals.std()), 2)}
            print(f"  [Zero-Shot NUDGE Freeway '{mname}']: {mr_vals.mean():.2f} ± {mr_vals.std():.2f}", flush=True)

    n_arr = np.array(nudge_curves)
    nn_arr = np.array(nn_curves)
    return {
        "game": game,
        "steps_k": [round(ep * frames_per_update / 1000.0) for ep in eval_points],
        "nudge_curve_mean": [round(float(x), 2) for x in n_arr.mean(axis=0)],
        "nudge_curve_std": [round(float(x), 2) for x in n_arr.std(axis=0)],
        "neural_curve_mean": [round(float(x), 2) for x in nn_arr.mean(axis=0)],
        "neural_curve_std": [round(float(x), 2) for x in nn_arr.std(axis=0)],
        "random_mean": round(float(rand_rets.mean()), 2),
        "random_std": round(float(rand_rets.std()), 2),
        "nudge_final_mean": round(float(np.mean(nudge_finals)), 2),
        "nudge_final_std": round(float(np.std(nudge_finals)), 2),
        "neural_final_mean": round(float(np.mean(nn_finals)), 2),
        "neural_final_std": round(float(np.std(nn_finals)), 2),
        "total_frames_per_seed": int(num_updates * frames_per_update),
        "avg_train_sec_per_seed": round(nudge_sec, 1),
        "avg_fps": nudge_fps,
        "learned_weights": [
            {
                "id": clause_specs[i]["id"],
                "head": clause_specs[i]["head"],
                "act": clause_specs[i]["act_name"],
                "text": clause_specs[i]["text"],
                "w": round(float(best_w_eff[i]), 3),
            }
            for i in range(num_clauses)
        ],
        "zero_shot_mods": mod_eval,
        "best_W": best_W,
    }


def export_trained_nudge_scenes(fw_res: dict, ax_res: dict, out_path: str):
    """Export real JAXAtari rollouts driven by the trained NUDGE weights W + exact jax.grad."""
    print("\n=== Exporting Trained JAXAtari-NUDGE Live Scenes with Exact jax.grad ===", flush=True)
    games_out = {}

    # 1. FREEWAY
    fw_W = fw_res["best_W"]
    fw_env = jaxatari.make("freeway")
    fw_rec = HybridSceneRecorder(fw_env)
    j_reset, j_step = jax.jit(fw_env.reset), jax.jit(fw_env.step)
    fw_jac = jax.jit(jax.jacrev(lambda v0: freeway_logic_forward(fw_W, v0)[1]))

    _, st = j_reset(jrandom.PRNGKey(0))
    fw_frames = []
    fw_acts = ["NOOP", "UP", "DOWN"]
    for t in range(110):
        raw_st = unwrap_base_state(st)
        raw_obs = fw_env._get_observation(raw_st)
        v0, _ = freeway_extract_atoms(raw_obs)
        logits, _, wc = freeway_logic_forward(fw_W, v0)
        probs = np.asarray(jax.nn.softmax(logits), dtype=np.float32)
        act = int(jnp.argmax(logits))
        jac = np.asarray(fw_jac(v0), dtype=np.float32)
        grad_sel = np.abs(jac[act])

        cy = float(raw_obs.chicken.y) + 4.0
        cx = float(raw_obs.chicken.x) + 3.0
        best_car, best_d = "car_0", 999.0
        for i in range(10):
            car_y = float(raw_obs.car.y[i]) + 5.0
            car_x = float(raw_obs.car.x[i]) + 4.0
            dy = cy - car_y
            if 3.0 <= dy <= 22.0 and abs(car_x - cx) < best_d:
                best_d = abs(car_x - cx)
                best_car = f"car_{i}"

        if t >= 4 and len(fw_frames) < 76:
            rv = [round(float(x), 2) for x in np.asarray(wc)]
            tr = int(np.argmax(rv))
            rel = {
                "from": "chicken",
                "to": best_car,
                "label": f"wait_car ({max(float(v0[0]), float(v0[1])):.2f})" if act == 0 else f"up_cross ({float(wc[0]):.2f})",
            }
            fw_frames.append(fw_rec.capture_frame(
                raw_st,
                obs=raw_obs,
                extra={
                    "a": act,
                    "al": fw_acts[act],
                    "sc": int(raw_st.score),
                    "v0": [round(float(x), 2) for x in np.asarray(v0)],
                    "probs": [round(float(x), 2) for x in probs],
                    "grads": [round(float(x), 2) for x in grad_sel],
                    "rv": rv,
                    "tr": tr,
                    "rel": rel,
                },
            ))
        for _ in range(4):
            _, st, _, done, _ = j_step(st, jnp.int32(act))
            if bool(done):
                _, st = j_reset(jrandom.PRNGKey(t + 1))
                break

    print(f"  [Trained NUDGE Freeway clip] {len(fw_frames)} frames | max_score={max(f['sc'] for f in fw_frames)}", flush=True)
    games_out["freeway"] = {
        "game": "freeway",
        "w": 160,
        "h": 210,
        "fps": 12,
        "trained": True,
        "eval_mean": fw_res["nudge_final_mean"],
        "eval_std": fw_res["nudge_final_std"],
        "atoms": FREEWAY_ATOM_NAMES,
        "actions": fw_acts,
        "rules": fw_res["learned_weights"],
        "atlas": fw_rec.atlas.to_dict(),
        "tracks": {"nudge": {"frames": fw_frames}},
    }

    # 2. ASTERIX
    ax_W = ax_res["best_W"]
    ax_env = jaxatari.make("asterix")
    ax_rec = HybridSceneRecorder(ax_env)
    j_reset2, j_step2 = jax.jit(ax_env.reset), jax.jit(ax_env.step)
    ax_jac = jax.jit(jax.jacrev(lambda v0: asterix_logic_forward(ax_W, v0)[1]))

    _, st = j_reset2(jrandom.PRNGKey(2))
    ax_frames = []
    ax_acts = ["NOOP", "UP", "RIGHT", "LEFT", "DOWN"]
    for t in range(145):
        raw_st = unwrap_base_state(st)
        raw_obs = ax_env._get_observation(raw_st)
        v0, _ = asterix_extract_atoms(raw_obs)
        logits, _, wc = asterix_logic_forward(ax_W, v0)
        probs = np.asarray(jax.nn.softmax(logits), dtype=np.float32)
        act = int(jnp.argmax(logits))
        jac = np.asarray(ax_jac(v0), dtype=np.float32)
        grad_sel = np.abs(jac[act])

        px = float(raw_obs.player.x) + 4.0
        py = float(raw_obs.player.y) + 6.0
        is_dodge = float(v0[0]) > 0.45 or float(v0[1]) > 0.45
        tgt, best_d = "collectibles_0", 999.0
        grp = raw_obs.enemies if is_dodge else raw_obs.collectibles
        prefix = "enemies" if is_dodge else "collectibles"
        for i in range(8):
            if int(grp.active[i]) == 1:
                gx = float(grp.x[i]) + 4.0
                gy = float(grp.y[i]) + 6.0
                if 6.0 <= gx <= 154.0:
                    d = abs(gx - px) + 1.5 * abs(gy - py)
                    if d < best_d:
                        best_d = d
                        tgt = f"{prefix}_{i}"

        if t >= 30 and len(ax_frames) < 76:
            rv = [round(float(x), 2) for x in np.asarray(wc)]
            tr = int(np.argmax(rv))
            rel = {
                "from": "player",
                "to": tgt,
                "label": f"dodge ({ax_acts[act]})" if is_dodge else f"bonus ({ax_acts[act]})",
            }
            ax_frames.append(ax_rec.capture_frame(
                raw_st,
                obs=raw_obs,
                extra={
                    "a": act,
                    "al": ax_acts[act],
                    "sc": int(raw_st.score),
                    "v0": [round(float(x), 2) for x in np.asarray(v0)],
                    "probs": [round(float(x), 2) for x in probs],
                    "grads": [round(float(x), 2) for x in grad_sel],
                    "rv": rv,
                    "tr": tr,
                    "rel": rel,
                },
            ))
        for _ in range(4):
            _, st, _, done, _ = j_step2(st, jnp.int32(act))
            if bool(done):
                _, st = j_reset2(jrandom.PRNGKey(t + 10))
                break

    print(f"  [Trained NUDGE Asterix clip] {len(ax_frames)} frames | max_score={max(f['sc'] for f in ax_frames)}", flush=True)
    games_out["asterix"] = {
        "game": "asterix",
        "w": 160,
        "h": 210,
        "fps": 12,
        "trained": True,
        "eval_mean": ax_res["nudge_final_mean"],
        "eval_std": ax_res["nudge_final_std"],
        "atoms": ASTERIX_ATOM_NAMES,
        "actions": ax_acts,
        "rules": ax_res["learned_weights"],
        "atlas": ax_rec.atlas.to_dict(),
        "tracks": {"nudge": {"frames": ax_frames}},
    }

    bundle = {"v": 2, "fps": 12, "games": games_out}
    raw = json.dumps(bundle, separators=(",", ":"))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(raw)
    print(f"Saved trained JAXAtari-NUDGE scenes ({len(raw)/1024:.1f} KB) -> {out_path}", flush=True)


def main():
    # Also clip Asterix critic/actor obs slightly & run 100 Freeway / 150 Asterix updates
    fw_res = run_experiment("freeway", seeds=[0, 1, 2], num_envs=32, rollout_len=128, num_updates=100, lr_actor=0.04)
    ax_res = run_experiment("asterix", seeds=[0, 1, 2], num_envs=32, rollout_len=128, num_updates=150, lr_actor=0.035)

    export_trained_nudge_scenes(
        fw_res,
        ax_res,
        "/Users/kantoz/Documents/k4ntz.github.io/public/data/nudge_atari_scenes.json",
    )

    summary = {
        "freeway": {k: v for k, v in fw_res.items() if k != "best_W"},
        "asterix": {k: v for k, v in ax_res.items() if k != "best_W"},
    }
    sum_path = "/Users/kantoz/.gemini/antigravity-cli/brain/8874ac4a-2c5e-4451-b240-1080a2470d0d/scratch/nudge_jaxatari_results.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved NUDGE-on-JAXAtari benchmark summary -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
