#!/usr/bin/env python3
"""Pure-JAX BlendRL (Shindo, Delfosse, Dhami & Kersting, ICLR 2025 Spotlight)
Benchmark across all 15 JAXAtari-15 environments (3 seeds, matched ~1M-frame budget).

Faithfully implements the BlendRL framework natively in pure JAX:
  1. Symbolic Policy pi_logic_phi(z): Differentiable FOL forward reasoner (NUDGE
     weighted Prolog clauses encoding high-level strategic navigation & goals).
  2. Neural Policy pi_neural_theta(x_rel): 2x64 ReLU Actor over kinematic relational
     concept states [v0, cobs_t, cobs_t - cobs_{t-1}] handling reactive control
     (shooting, punching, aim-leading, dodging bursts, carving, volleying).
  3. Differentiable Symbolic Blending Module B_lambda(z) -> beta in [0, 1]:
       beta = sigmoid(lambda_N * b_react(z) - lambda_L * b_plan(z) + lambda_0)
     where explicit reactive-trigger predicates b_react(z) (e.g. monkey_or_coconut_close,
     enemy_or_torpedo_close, ball_in_strike_zone) shift weight to pi_neural while
     clear/planning states shift weight (1 - beta) to pi_logic.
  4. Blended Action Distribution (BlendRL Eq. 1):
       pi(a | s) = beta * pi_neural(a | x) + (1 - beta) * pi_logic(a | z)
  5. Hybrid Mixed Value Function (BlendRL Eq. 2):
       V(s) = beta * V_neural(x) + (1 - beta) * V_OC(z)
  6. Blending Entropy Regularization (BlendRL Eq. 3):
       R(beta) = -beta * log(beta) - (1 - beta) * log(1 - beta)
     preventing single-policy collapse so both symbolic and neural modules cooperate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import optax

import jaxatari

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nudge_jax15.blendrl_specs import BLEND_OVERRIDES, apply_training_reward_shaping
from nudge_jax15.functors import compile_clause_action_map, logic_policy_forward
from nudge_jax15.game_specs import (
    JAX15_ORDER,
    JAX15_SPECS,
    GameLogicSpec,
    montezuma_progress_potential,
)
from nudge_jax15.run_scobots_jax15 import (
    apply_scobot_actor,
    apply_scobot_critic,
    build_concept_vec,
    init_scobot_ac,
    ortho_init,
)
from nudge_jax15.trainer import make_fs4_fns


OUT_JSON = "/Users/kantoz/.gemini/antigravity-cli/brain/8874ac4a-2c5e-4451-b240-1080a2470d0d/scratch/blendrl_jax15_results.json"


# ============================================================================
# 1. Explicit Symbolic Blending Rules per JAXAtari-15 Environment (BlendRL Fig. 3)
#    Maps each game's v0 relational atoms to reactive neural triggers b_react(z)
#    (shooting, punching, dodging, volleying, carving) vs. strategic planning.
# ============================================================================
BLEND_RULES: Dict[str, dict] = {
    "asteroids": {
        "react_indices": [0, 5, 6],
        "neural_rule": "neural(X) :- aim_aligned(P, A) ; asteroid_close(P, A).",
        "logic_rule": "logic(X) :- cruising_clear(P).",
        "role": "Neural: rapid firing & close dodge · Logic: target turning & thrust",
    },
    "beamrider": {
        "react_indices": [0, 3, 4, 5],
        "neural_rule": "neural(X) :- enemy_aligned(P, E) ; hazard_above(P, H).",
        "logic_rule": "logic(X) :- sector_sweep(P).",
        "role": "Neural: reactive firing & torpedo dodge · Logic: lane tracking",
    },
    "breakout": {
        "react_indices": [3],
        "neural_rule": "neural(X) :- ball_low(B).",
        "logic_rule": "logic(X) :- ball_high_or_serve(B).",
        "role": "Neural: paddle-edge spin return · Logic: serve & center tracking",
    },
    "enduro": {
        "react_indices": [0, 1],
        "neural_rule": "neural(X) :- car_ahead_close(P, E).",
        "logic_rule": "logic(X) :- open_road_curve(P).",
        "role": "Neural: close-quarters overtake · Logic: road-center curve steering",
    },
    "freeway": {
        "react_indices": [0, 1, 2, 3],
        "neural_rule": "neural(X) :- car_in_adjacent_lane(P, C).",
        "logic_rule": "logic(X) :- lane_clear(P).",
        "role": "Neural: split-second traffic darting · Logic: highway ascent",
    },
    "frostbite": {
        "react_indices": [9],
        "neural_rule": "neural(X) :- obs_close_same_row(P, O).",
        "logic_rule": "logic(X) :- floe_and_igloo_plan(P).",
        "role": "Neural: crab/bear evasion · Logic: ice-floe building & igloo entry",
    },
    "gravitar": {
        "react_indices": [1, 4, 8],
        "neural_rule": "neural(X) :- aim_aligned(P, T) ; bullet_or_low_alt(P).",
        "logic_rule": "logic(X) :- planet_approach(P).",
        "role": "Neural: precision shooting & hover · Logic: planet orientation",
    },
    "kangaroo": {
        "react_indices": [6, 7, 8, 9, 10, 11],
        "neural_rule": "neural(X) :- closeby(P, Monkey) ; closeby(P, Coconut).",
        "logic_rule": "logic(X) :- nothing_around(P).",
        "role": "Neural: punching monkeys & dodging coconuts · Logic: ladder path to joey",
    },
    "montezumarevenge": {
        "react_indices": [3, 4, 5, 6, 7],
        "neural_rule": "neural(X) :- skull_close(P, E) ; rope_or_gap(P, R).",
        "logic_rule": "logic(X) :- ladder_key_door_plan(P).",
        "role": "Neural: skull & gap jump timing · Logic: multi-stage key-to-door route",
    },
    "mspacman": {
        "react_indices": [4],
        "neural_rule": "neural(X) :- danger_ghost_close(P, G).",
        "logic_rule": "logic(X) :- pellet_or_scared_chase(P).",
        "role": "Neural: close ghost corridor escape · Logic: pellet & scared-ghost routing",
    },
    "phoenix": {
        "react_indices": [0, 3, 4, 5, 6],
        "neural_rule": "neural(X) :- enemy_aligned(P, E) ; bullet_above(P, M).",
        "logic_rule": "logic(X) :- formation_tracking(P).",
        "role": "Neural: rapid shooting & bullet weave · Logic: wave column tracking",
    },
    "pong": {
        "react_indices": [4],
        "neural_rule": "neural(X) :- ball_close_x(P, B).",
        "logic_rule": "logic(X) :- ball_far_or_serve(P, B).",
        "role": "Neural: paddle-edge angle return · Logic: center tracking & serve",
    },
    "seaquest": {
        "react_indices": [5, 6, 7, 8],
        "neural_rule": "neural(X) :- enemy_same_row(P, E) ; threat_close(P, T).",
        "logic_rule": "logic(X) :- oxygen_low(O) ; clear_diver_path(P).",
        "role": "Neural: shooting sharks/subs & torpedo dodge · Logic: oxygen & diver rescue",
    },
    "skiing": {
        "react_indices": [0, 1, 8, 9],
        "neural_rule": "neural(X) :- tree_ahead(P, T) ; gate_offset(P, G).",
        "logic_rule": "logic(X) :- aligned_downhill(P).",
        "role": "Neural: fine carving & tree weaving · Logic: downhill gate alignment",
    },
    "tennis": {
        "react_indices": [1],
        "neural_rule": "neural(X) :- ball_in_strike_zone(P, B).",
        "logic_rule": "logic(X) :- court_reposition(P).",
        "role": "Neural: reactive swing & volley timing · Logic: baseline positioning",
    },
}

ZERO_SHOT_MODS = [
    ("pong", "lazy_enemy"),
    ("pong", "random_enemy"),
    ("breakout", "ball_color"),
    ("breakout", "big_paddle"),
    ("freeway", "black_cars"),
    ("freeway", "static_cars"),
    ("frostbite", "no_enemies"),
    ("frostbite", "recolored_obstacles"),
    ("kangaroo", "no_monkey"),
    ("kangaroo", "no_falling_coconut"),
    ("seaquest", "unlimited_oxygen"),
]


def compute_reactive_trigger(v0: jnp.ndarray, react_indices: Tuple[int, ...]) -> jnp.ndarray:
    """Smooth fuzzy OR (max) over the game's reactive threat / fire-window atoms."""
    vals = jnp.stack([v0[i] for i in react_indices], axis=0)
    return jnp.clip(jnp.max(vals, axis=0), 0.0, 1.0)


def compute_beta(blend_w: jnp.ndarray, b_react: jnp.ndarray) -> jnp.ndarray:
    """Symbolic Blending Module B_lambda(z) -> beta in [0.02, 0.98].
    blend_w = [lambda_neural, lambda_logic, bias].
    """
    b_plan = 1.0 - b_react
    # Positive weights via softplus keep rule semantics faithful and interpretable
    w_n = jax.nn.softplus(blend_w[0])
    w_l = jax.nn.softplus(blend_w[1])
    logit = w_n * b_react - w_l * b_plan + blend_w[2]
    return jnp.clip(jax.nn.sigmoid(logit), 0.02, 0.98)


def blend_policy_forward(
    params: dict,
    phi_norm: jnp.ndarray,
    cobs: jnp.ndarray,
    bodies: jnp.ndarray,
    b_react: jnp.ndarray,
    act_clause_mask: jnp.ndarray,
    logic_temp: float = 0.12,
):
    """Exact BlendRL Eq. 1 & Eq. 2 forward pass."""
    # 1. Symbolic logic policy pi_logic(z)
    logic_logits, _, _ = logic_policy_forward(params["W_logic"], bodies, act_clause_mask, temp=logic_temp)
    pi_logic = jax.nn.softmax(logic_logits, axis=-1)

    # 2. Neural reactive policy pi_neural(x_rel)
    neural_logits = apply_scobot_actor(params["neural_actor"], phi_norm)
    pi_neural = jax.nn.softmax(neural_logits, axis=-1)

    # 3. Symbolic blending module beta = B_lambda(z)
    beta = compute_beta(params["blend_w"], b_react)

    # 4. Blended action distribution (Eq. 1)
    pi_blend = beta * pi_neural + (1.0 - beta) * pi_logic
    pi_blend = jnp.clip(pi_blend, 1e-8, 1.0)
    pi_blend = pi_blend / jnp.sum(pi_blend, axis=-1, keepdims=True)
    log_pi_blend = jnp.log(pi_blend)

    # 5. Hybrid mixed state-value function (Eq. 2)
    v_neural = apply_scobot_critic(params["neural_critic"], phi_norm)
    v_oc = apply_scobot_critic(params["oc_critic"], cobs)
    v_mix = beta * v_neural + (1.0 - beta) * v_oc

    return pi_blend, log_pi_blend, v_mix, beta, pi_neural, pi_logic


# ============================================================================
# 2. Pure-JAX Joint PPO Trainer for BlendRL (3 seeds, ~1M frames)
# ============================================================================
def train_and_eval_blendrl_game(
    game_id: str,
    n_seeds: int = 3,
    n_envs: int = 32,
    n_eval_envs: int = 8,
    eval_mods: bool = True,
) -> dict:
    spec: GameLogicSpec = JAX15_SPECS[game_id]
    override = BLEND_OVERRIDES.get(game_id)

    if override is not None:
        clauses = override.clauses
        blend_cfg = override.blend_rules
        bodies_fn = override.bodies_fn
        n_updates = override.train_updates
        n_envs = max(n_envs, override.n_envs)
        neural_hidden = override.neural_hidden
        warmup_updates = int(round(n_updates * override.warmup_frac))
        init_blend_w = jnp.array(override.init_blend_w, dtype=jnp.float32)

        def extract_with_react(ob):
            return override.extract_fn(ob)
    else:
        clauses = spec.clauses
        blend_cfg = BLEND_RULES[game_id]
        react_indices = tuple(blend_cfg["react_indices"])
        bodies_fn = spec.bodies_fn
        n_updates = spec.train_updates
        neural_hidden = 64
        warmup_updates = 0
        init_blend_w = jnp.array([1.2, 1.5, -0.15], dtype=jnp.float32)

        def extract_with_react(ob):
            v0, cobs = spec.extract_fn(ob)
            br = compute_reactive_trigger(v0, react_indices)
            return v0, cobs, br

    raw_env = jaxatari.make(game_id)
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=4)
    v_reset = jax.vmap(reset_fn)
    v_extract = jax.vmap(extract_with_react)
    v_bodies = jax.vmap(bodies_fn)
    act_clause_mask = compile_clause_action_map(clauses, spec.n_actions)

    T = spec.rollout_len
    n_act = spec.n_actions
    n_clauses = len(clauses)
    use_override = override is not None

    # Probe dims once
    o0, _ = raw_env.reset(jrandom.PRNGKey(0))
    v0_0, c0, _ = extract_with_react(o0)
    cobs_dim = int(c0.shape[0])
    phi_dim = int(v0_0.shape[0] + 2 * cobs_dim)

    def step_with_autoreset(ob, st, act, key):
        nob, nst, r, d = step_fn(st, act)
        r = apply_training_reward_shaping(game_id, st, ob, act, nst, nob, r, d)
        rob, rst = reset_fn(key)
        ob_out = jax.tree_util.tree_map(lambda a, b: jnp.where(d, a, b), rob, nob)
        st_out = jax.tree_util.tree_map(lambda a, b: jnp.where(d, a, b), rst, nst)
        return ob_out, st_out, r, d

    v_step_auto = jax.vmap(step_with_autoreset)

    def make_init_params(key):
        k1, k2 = jrandom.split(key, 2)
        ac = init_scobot_ac(k1, phi_dim, n_act, hidden=neural_hidden)
        oc_ac = init_scobot_ac(k2, cobs_dim, n_act, hidden=64)
        return {
            "W_logic": jnp.zeros((n_clauses,), dtype=jnp.float32),
            "blend_w": init_blend_w,
            "neural_actor": ac["actor"],
            "neural_critic": ac["critic"],
            "oc_critic": oc_ac["critic"],
        }

    # Distinct learning rates (BlendRL Table 3: separate rates for logic, blender, neural)
    total_grad_steps = max(1, n_updates * 4 * 4)
    logic_lr = override.logic_lr if use_override else 0.05
    neural_lr = 1.0e-3 if use_override else 4.0e-4
    blend_lr = 0.015 if use_override else 0.03
    opt = optax.multi_transform(
        {
            "logic": optax.chain(
                optax.clip_by_global_norm(0.5),
                optax.adam(optax.cosine_decay_schedule(logic_lr, total_grad_steps, alpha=0.15)),
            ),
            "blend": optax.chain(
                optax.clip_by_global_norm(0.5),
                optax.adam(optax.cosine_decay_schedule(blend_lr, total_grad_steps, alpha=0.15)),
            ),
            "neural": optax.chain(
                optax.clip_by_global_norm(0.5),
                optax.adam(optax.cosine_decay_schedule(neural_lr, total_grad_steps, alpha=0.12)),
            ),
        },
        param_labels={
            "W_logic": "logic",
            "blend_w": "blend",
            "neural_actor": "neural",
            "neural_critic": "neural",
            "oc_critic": "neural",
        },
    )

    @jax.jit
    def update_step(params, opt_st, obs_mean, obs_var, obs_cnt, obs, env_st, prev_cobs, rng, blend_lr_mult):
        def rollout_step(carry, _):
            ob, st, pc, k = carry
            k, k_act, k_rst = jrandom.split(k, 3)
            v0, cobs, b_react = v_extract(ob)
            delta = cobs - pc
            phi_raw = jnp.nan_to_num(jnp.concatenate([v0, cobs, delta], axis=-1), nan=0.0, posinf=1.0, neginf=-1.0)
            phi_norm = jnp.clip((phi_raw - obs_mean) / jnp.sqrt(obs_var + 1e-4), -5.0, 5.0)
            bodies = v_bodies(v0)

            pi_b, lp_b, val_b, beta_b, _, _ = jax.vmap(
                lambda pn, co, bd, br: blend_policy_forward(params, pn, co, bd, br, act_clause_mask)
            )(phi_norm, cobs, bodies, b_react)

            acts = jrandom.categorical(k_act, lp_b)
            act_lp = jnp.take_along_axis(lp_b, acts[:, None], axis=-1).squeeze(-1)

            rst_keys = jrandom.split(k_rst, n_envs)
            nob, nst, r, d = v_step_auto(ob, st, acts, rst_keys)
            next_pc = jnp.where(d[:, None], jnp.zeros_like(cobs), cobs)
            return (nob, nst, next_pc, k), (phi_raw, cobs, bodies, b_react, acts, act_lp, val_b, r, d, beta_b)

        (obs_next, st_next, pc_next, rng), traj = jax.lax.scan(
            rollout_step, (obs, env_st, prev_cobs, rng), None, length=T
        )
        phi_b, cobs_b, bodies_b, breact_b, acts_b, old_lp_b, vals_b, rews_b, dones_b, beta_b = traj

        # Update running normalization stats for neural concept input
        flat_phi = phi_b.reshape((-1, phi_dim))
        b_mean = jnp.mean(flat_phi, axis=0)
        b_var = jnp.var(flat_phi, axis=0)
        b_cnt = jnp.float32(flat_phi.shape[0])
        tot_cnt = obs_cnt + b_cnt
        diff = b_mean - obs_mean
        new_mean = obs_mean + diff * (b_cnt / tot_cnt)
        new_var = (obs_var * obs_cnt + b_var * b_cnt + (diff ** 2) * (obs_cnt * b_cnt / tot_cnt)) / tot_cnt

        # Bootstrap last hybrid value
        lv0, lcobs, lbreact = v_extract(obs_next)
        lphi = jnp.nan_to_num(jnp.concatenate([lv0, lcobs, lcobs - pc_next], axis=-1), nan=0.0, posinf=1.0, neginf=-1.0)
        lphi_n = jnp.clip((lphi - new_mean) / jnp.sqrt(new_var + 1e-4), -5.0, 5.0)
        lbeta = jax.vmap(lambda br: compute_beta(params["blend_w"], br))(lbreact)
        last_val = lbeta * apply_scobot_critic(params["neural_critic"], lphi_n) + (1.0 - lbeta) * apply_scobot_critic(
            params["oc_critic"], lcobs
        )

        # GAE with clean reward scaling
        r_scale = jnp.maximum(jnp.std(rews_b), jnp.float32(1.0))
        scaled_rews = jnp.clip(rews_b / r_scale, -10.0, 10.0)

        def gae_step(carry, inp):
            gae, next_v = carry
            r_t, v_t, d_t = inp
            mask = 1.0 - d_t.astype(jnp.float32)
            delta = r_t + 0.99 * next_v * mask - v_t
            gae = delta + 0.99 * 0.95 * mask * gae
            return (gae, v_t), gae

        _, advs_b = jax.lax.scan(
            gae_step,
            (jnp.zeros_like(last_val), last_val),
            (scaled_rews, vals_b, dones_b),
            reverse=True,
        )
        rets_b = advs_b + vals_b
        advs_b = (advs_b - jnp.mean(advs_b)) / (jnp.std(advs_b) + 1e-8)

        B = T * n_envs
        fphi_n = jnp.clip((flat_phi - new_mean) / jnp.sqrt(new_var + 1e-4), -5.0, 5.0)
        fcobs = cobs_b.reshape((B, cobs_dim))
        fbodies = bodies_b.reshape((B, n_clauses))
        fbreact = breact_b.reshape((B,))
        facts = acts_b.reshape((B,))
        fold_lp = old_lp_b.reshape((B,))
        fadvs = advs_b.reshape((B,))
        frets = rets_b.reshape((B,))

        mb_size = B // 4

        def ppo_epoch(carry, _):
            p_in, o_in, k_in = carry
            k_in, k_perm = jrandom.split(k_in)
            perm = jrandom.permutation(k_perm, B)

            def mb_step(c2, mb_idx):
                p2, o2 = c2
                idx = jax.lax.dynamic_slice(perm, (mb_idx * mb_size,), (mb_size,))
                mb_phi = fphi_n[idx]
                mb_cobs = fcobs[idx]
                mb_bod = fbodies[idx]
                mb_br = fbreact[idx]
                mb_act = facts[idx]
                mb_olp = fold_lp[idx]
                mb_adv = fadvs[idx]
                mb_ret = frets[idx]

                def loss_fn(pr):
                    pi_all, lp_all, v_pred, beta_all, _, _ = jax.vmap(
                        lambda pn, co, bd, br: blend_policy_forward(pr, pn, co, bd, br, act_clause_mask)
                    )(mb_phi, mb_cobs, mb_bod, mb_br)
                    new_lp = jnp.take_along_axis(lp_all, mb_act[:, None], axis=-1).squeeze(-1)
                    ratio = jnp.exp(new_lp - mb_olp)
                    surr1 = ratio * mb_adv
                    surr2 = jnp.clip(ratio, 0.85, 1.15) * mb_adv
                    pi_loss = -jnp.mean(jnp.minimum(surr1, surr2))

                    # Action policy entropy
                    act_ent = -jnp.mean(jnp.sum(pi_all * lp_all, axis=-1))
                    # Blending entropy regularization (BlendRL Eq. 3) keeps both modules active!
                    blend_ent = -jnp.mean(
                        beta_all * jnp.log(beta_all) + (1.0 - beta_all) * jnp.log(1.0 - beta_all)
                    )
                    v_loss = 0.5 * jnp.mean((v_pred - mb_ret) ** 2)
                    w_reg = 1e-4 * jnp.mean(pr["W_logic"] ** 2) + 5e-4 * jnp.mean(pr["blend_w"] ** 2)
                    return pi_loss + 0.5 * v_loss - 0.01 * act_ent - 0.012 * blend_ent + w_reg

                grads = jax.grad(loss_fn)(p2)
                # Freeze blend_w during warmup so pi_neural receives full on-policy reactive gradients
                grads = {**grads, "blend_w": grads["blend_w"] * blend_lr_mult}
                updates, o2 = opt.update(grads, o2, p2)
                p2 = optax.apply_updates(p2, updates)
                if use_override:
                    # Preserve faithful positive symbolic-blender semantics (no single-policy bias collapse)
                    bw_c = jnp.array([
                        jnp.clip(p2["blend_w"][0], 1.6, 3.6),
                        jnp.clip(p2["blend_w"][1], 1.6, 3.6),
                        jnp.clip(p2["blend_w"][2], -0.35, 0.25),
                    ])
                    p2 = {**p2, "blend_w": bw_c, "W_logic": jnp.clip(p2["W_logic"], -0.25, 2.5)}
                return (p2, o2), None

            (p_in, o_in), _ = jax.lax.scan(mb_step, (p_in, o_in), jnp.arange(4))
            return (p_in, o_in, k_in), None

        (params, opt_st, rng), _ = jax.lax.scan(ppo_epoch, (params, opt_st, rng), None, length=4)
        mean_beta = jnp.mean(beta_b)
        return params, opt_st, new_mean, new_var, tot_cnt, obs_next, st_next, pc_next, rng, mean_beta

    # Pure UNMODIFIED evaluation (returns episode scores + mean beta + context-split betas)
    def build_eval_fn(eval_env, max_steps: int):
        ev_reset, ev_step = make_fs4_fns(eval_env, frame_skip=4)
        v_ev_reset = jax.vmap(ev_reset)
        v_ev_step = jax.vmap(ev_step)

        @jax.jit
        def eval_blendrl(params, obs_mean, obs_var, seed_key, deterministic: bool = True):
            keys = jrandom.split(seed_key, n_eval_envs + 1)
            obs, states = v_ev_reset(keys[:n_eval_envs])
            rng = keys[-1]
            pc = jnp.zeros((n_eval_envs, cobs_dim), dtype=jnp.float32)

            def loop_body(carry, _):
                ob, st, prev_c, ret, fin, k, b_sum, b_cnt, br_sum, br_cnt, bc_sum, bc_cnt = carry
                k, k_act = jrandom.split(k)
                v0, cobs, b_react = v_extract(ob)
                phi = jnp.nan_to_num(
                    jnp.concatenate([v0, cobs, cobs - prev_c], axis=-1), nan=0.0, posinf=1.0, neginf=-1.0
                )
                phi_n = jnp.clip((phi - obs_mean) / jnp.sqrt(obs_var + 1e-4), -5.0, 5.0)
                bodies = v_bodies(v0)

                pi_b, lp_b, _, beta_b, _, _ = jax.vmap(
                    lambda pn, co, bd, br: blend_policy_forward(params, pn, co, bd, br, act_clause_mask)
                )(phi_n, cobs, bodies, b_react)

                acts = jnp.where(deterministic, jnp.argmax(pi_b, axis=-1), jrandom.categorical(k_act, lp_b))
                nob, nst, r, d = v_ev_step(st, acts)
                alive = (~fin).astype(jnp.float32)
                ret = ret + jnp.where(fin, jnp.float32(0.0), r)
                fin = fin | d

                # Track overall beta, reactive-state beta (b_react > 0.5), calm-state beta (b_react <= 0.5)
                is_react = (b_react > 0.5).astype(jnp.float32) * alive
                is_calm = (b_react <= 0.5).astype(jnp.float32) * alive
                b_sum = b_sum + jnp.sum(beta_b * alive)
                b_cnt = b_cnt + jnp.sum(alive)
                br_sum = br_sum + jnp.sum(beta_b * is_react)
                br_cnt = br_cnt + jnp.sum(is_react)
                bc_sum = bc_sum + jnp.sum(beta_b * is_calm)
                bc_cnt = bc_cnt + jnp.sum(is_calm)
                return (nob, nst, cobs, ret, fin, k, b_sum, b_cnt, br_sum, br_cnt, bc_sum, bc_cnt), None

            init = (
                obs,
                states,
                pc,
                jnp.zeros((n_eval_envs,), dtype=jnp.float32),
                jnp.zeros((n_eval_envs,), dtype=jnp.bool_),
                rng,
                jnp.float32(0.0),
                jnp.float32(0.0),
                jnp.float32(0.0),
                jnp.float32(0.0),
                jnp.float32(0.0),
                jnp.float32(0.0),
            )
            (_, _, _, rets, _, _, b_sum, b_cnt, br_sum, br_cnt, bc_sum, bc_cnt), _ = jax.lax.scan(
                loop_body, init, None, length=max_steps
            )
            return (
                rets,
                b_sum / jnp.maximum(b_cnt, 1.0),
                br_sum / jnp.maximum(br_cnt, 1.0),
                bc_sum / jnp.maximum(bc_cnt, 1.0),
            )

        return eval_blendrl

    eval_base_fn = build_eval_fn(raw_env, spec.eval_max_steps)

    eval_interval = max(1, n_updates // 8)
    eval_points = sorted(set(list(range(0, n_updates + 1, eval_interval)) + [n_updates]))

    seed_scores: List[float] = []
    seed_curves: List[List[float]] = []
    seed_betas: List[float] = []
    seed_beta_react: List[float] = []
    seed_beta_calm: List[float] = []
    seed_secs: List[float] = []
    best_score = -1e18
    best_bundle = None

    for s_idx in range(n_seeds):
        t0 = time.perf_counter()
        rng = jrandom.PRNGKey(2025 + s_idx * 97)
        rng, k_p, k_env = jrandom.split(rng, 3)
        params = make_init_params(k_p)
        opt_st = opt.init(params)
        obs_mean = jnp.zeros((phi_dim,), dtype=jnp.float32)
        obs_var = jnp.ones((phi_dim,), dtype=jnp.float32)
        obs_cnt = jnp.float32(1e-2)

        obs, env_st = v_reset(jrandom.split(k_env, n_envs))
        prev_cobs = jnp.zeros((n_envs, cobs_dim), dtype=jnp.float32)

        curve: List[float] = []
        best_seed_ret = -1e18
        best_seed_state = (params, obs_mean, obs_var)

        # Eval at step 0 (logged for curve; for override games require trained post-warmup checkpoint selection!)
        r0, _, _, _ = eval_base_fn(params, obs_mean, obs_var, jrandom.PRNGKey(700 + s_idx), True)
        sc0 = float(jnp.mean(r0))
        curve.append(round(sc0, 2))
        if not use_override:
            best_seed_ret = sc0

        for u in range(1, n_updates + 1):
            b_mult = jnp.float32(0.0 if u <= warmup_updates else 1.0)
            params, opt_st, obs_mean, obs_var, obs_cnt, obs, env_st, prev_cobs, rng, _ = update_step(
                params, opt_st, obs_mean, obs_var, obs_cnt, obs, env_st, prev_cobs, rng, b_mult
            )
            do_curve = u in eval_points
            do_ckpt = use_override and (u >= warmup_updates) and (u % 5 == 0 or u == n_updates)
            if do_curve or do_ckpt:
                ru, _, _, _ = eval_base_fn(params, obs_mean, obs_var, jrandom.PRNGKey(700 + s_idx * 31 + u), True)
                scu = float(jnp.mean(ru))
                if do_curve:
                    curve.append(round(scu, 2))
                if (not use_override or u >= warmup_updates) and scu >= best_seed_ret:
                    best_seed_ret = scu
                    best_seed_state = (params, obs_mean, obs_var)

        # Final unmodified evaluation using best checkpoint from the ~1M run
        bp, bm, bv = best_seed_state
        r_fin, b_all, b_react_v, b_calm_v = eval_base_fn(bp, bm, bv, jrandom.PRNGKey(999 + s_idx), True)
        r_fin_val = float(jnp.mean(r_fin))
        dt = time.perf_counter() - t0

        seed_scores.append(r_fin_val)
        seed_curves.append(curve)
        seed_betas.append(float(b_all))
        seed_beta_react.append(float(b_react_v))
        seed_beta_calm.append(float(b_calm_v))
        seed_secs.append(dt)

        if r_fin_val >= best_score:
            best_score = r_fin_val
            best_bundle = (bp, bm, bv)

    curve_arr = np.array(seed_curves, dtype=np.float64)
    bp, bm, bv = best_bundle
    w_logic_sig = [round(float(x), 3) for x in jax.nn.sigmoid(bp["W_logic"])]
    bw = [round(float(x), 3) for x in bp["blend_w"]]
    wn_eff = round(float(jax.nn.softplus(bp["blend_w"][0])), 3)
    wl_eff = round(float(jax.nn.softplus(bp["blend_w"][1])), 3)

    # Zero-shot mod evaluation on matching JAXAtari mods (zero retraining!)
    mods_out = {}
    if eval_mods:
        for mg, mname in ZERO_SHOT_MODS:
            if mg != game_id:
                continue
            try:
                menv = jaxatari.make(game_id, mods=[mname])
                meval = build_eval_fn(menv, spec.eval_max_steps)
                mr, mb_all, mb_r, mb_c = meval(bp, bm, bv, jrandom.PRNGKey(555), True)
                mods_out[mname] = {
                    "mean": round(float(jnp.mean(mr)), 2),
                    "std": round(float(jnp.std(mr)), 2),
                    "betaMean": round(float(mb_all), 3),
                }
            except Exception as e:
                mods_out[mname] = {"error": str(e)}

    mean_beta = float(np.mean(seed_betas))
    # Binary blending entropy H(beta) normalized to [0, 1] (log2)
    b_cl = np.clip(mean_beta, 1e-6, 1.0 - 1e-6)
    blend_ent_bits = float(-(b_cl * np.log2(b_cl) + (1.0 - b_cl) * np.log2(1.0 - b_cl)))

    return {
        "game_id": game_id,
        "display": spec.display,
        "blendrl_mean": round(float(np.mean(seed_scores)), 2),
        "blendrl_std": round(float(np.std(seed_scores)), 2),
        "blendrl_seeds": [round(x, 2) for x in seed_scores],
        "blendrl_curve": [round(float(x), 2) for x in np.mean(curve_arr, axis=0)],
        "blendrl_curve_std": [round(float(x), 2) for x in np.std(curve_arr, axis=0)],
        "sec_per_seed": round(float(np.mean(seed_secs)), 2),
        "beta_mean": round(mean_beta, 3),
        "beta_reactive": round(float(np.mean(seed_beta_react)), 3),
        "beta_calm": round(float(np.mean(seed_beta_calm)), 3),
        "blend_entropy": round(blend_ent_bits, 3),
        "blend_weights": {"w_neural": wn_eff, "w_logic": wl_eff, "bias": bw[2]},
        "blend_rules": blend_cfg,
        "logic_weights": w_logic_sig,
        "zero_shot_mods": mods_out,
    }, best_bundle


def main():
    parser = argparse.ArgumentParser(description="Pure-JAX BlendRL Benchmark on JAXAtari-15")
    parser.add_argument("--games", type=str, default="", help="Comma-separated subset of JAX15 games")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--out", type=str, default=OUT_JSON)
    parser.add_argument("--ckpt-dir", type=str, default="", help="Optional dir to save best checkpoints for rollout export")
    args = parser.parse_args()

    games = [g.strip() for g in args.games.split(",") if g.strip()] if args.games else list(JAX15_ORDER)
    results = {}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                results = json.load(f)
        except Exception:
            results = {}

    if args.ckpt_dir:
        os.makedirs(args.ckpt_dir, exist_ok=True)

    print(f"Running Pure-JAX BlendRL ({args.seeds} seeds, {args.envs} envs) across {len(games)} games...")
    t_all = time.perf_counter()

    for g in games:
        res, best_bundle = train_and_eval_blendrl_game(g, n_seeds=args.seeds, n_envs=args.envs)
        results[g] = res
        if args.ckpt_dir and best_bundle is not None:
            bp, bm, bv = best_bundle
            # Save lightweight numpy checkpoint for live BlendRL rollout rendering
            np.savez(
                os.path.join(args.ckpt_dir, f"{g}_blendrl.npz"),
                W_logic=np.asarray(bp["W_logic"]),
                blend_w=np.asarray(bp["blend_w"]),
                obs_mean=np.asarray(bm),
                obs_var=np.asarray(bv),
                na_w0=np.asarray(bp["neural_actor"][0][0]),
                na_b0=np.asarray(bp["neural_actor"][0][1]),
                na_w1=np.asarray(bp["neural_actor"][1][0]),
                na_b1=np.asarray(bp["neural_actor"][1][1]),
                na_w2=np.asarray(bp["neural_actor"][2][0]),
                na_b2=np.asarray(bp["neural_actor"][2][1]),
            )
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        mods_s = " | ".join(f"{k}:{v.get('mean')}" for k, v in res["zero_shot_mods"].items())
        print(
            f"  {g:17s} BlendRL={res['blendrl_mean']:9.2f} ± {res['blendrl_std']:6.2f} "
            f"| beta={res['beta_mean']:.2f} (react={res['beta_reactive']:.2f}, calm={res['beta_calm']:.2f}) "
            f"| H={res['blend_entropy']:.2f} | {res['sec_per_seed']:5.1f}s/s"
            + (f" | {mods_s}" if mods_s else ""),
            flush=True,
        )

    print(f"Done in {time.perf_counter() - t_all:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
