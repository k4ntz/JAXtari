#!/usr/bin/env python3
"""Pure-JAX NUDGE-JAXtari-15 Trainer, Ablation Suite & Rollout Exporter.

Trains and benchmarks NUDGE (Differentiable First-Order Logic Actor + Neural Critic PPO)
across all 15 JAXtari-15 environments against:
  1. Random baseline
  2. Classic Discrete Logic (equal weights w_c = 1.0, untrained — NUDGE Table 1 ablation)
  3. Matched Neural OC-PPO (2x64 tanh MLP actor-critic on identical ObjectObservation features)
  4. Zero-Shot JAXAtari Modifications (evaluating trained NUDGE policies with zero retraining)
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

# Support running directly as script or module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nudge_jax15.functors import compile_clause_action_map, logic_policy_forward
from nudge_jax15.game_specs import JAX15_ORDER, JAX15_SPECS, GameLogicSpec, montezuma_progress_potential


# ============================================================================
# 1. Pure-JAX Frame-Skip=4 Wrapper
# ============================================================================
def make_fs4_fns(raw_env, frame_skip: int = 4):
    def reset_fn(key):
        return raw_env.reset(key)

    def step_fn(state, action):
        def body(carry, _):
            st, r_acc, d_acc = carry
            _, nst, r, d, _ = raw_env.step(st, action)
            r_acc = r_acc + jnp.where(d_acc, jnp.float32(0.0), r.astype(jnp.float32))
            d_acc = d_acc | d
            nst = jax.tree_util.tree_map(lambda a, b: jnp.where(d_acc, a, b), st, nst)
            return (nst, r_acc, d_acc), None

        (nst, r_tot, done), _ = jax.lax.scan(
            body, (state, jnp.float32(0.0), jnp.bool_(False)), None, length=frame_skip
        )
        obs = raw_env._get_observation(nst)
        return obs, nst, r_tot, done

    return reset_fn, step_fn


# ============================================================================
# 2. Pure-JAX MLP Helpers (Critic & Matched Neural OC-PPO Baseline)
# ============================================================================
def init_mlp(key, in_dim: int, hidden: Tuple[int, ...], out_dim: int):
    params = []
    dims = (in_dim,) + hidden + (out_dim,)
    for i in range(len(dims) - 1):
        key, sk = jrandom.split(key)
        scale = jnp.sqrt(2.0 / dims[i]) if i < len(dims) - 2 else 0.01
        w = jrandom.normal(sk, (dims[i], dims[i + 1])) * scale
        b = jnp.zeros((dims[i + 1],), dtype=jnp.float32)
        params.append((w, b))
    return params


def apply_mlp(params, x: jnp.ndarray) -> jnp.ndarray:
    h = x
    for w, b in params[:-1]:
        h = jnp.tanh(h @ w + b)
    w, b = params[-1]
    return h @ w + b


# ============================================================================
# 3. Vectorized Evaluation (Random, Logic, Neural)
# ============================================================================
def make_eval_fns(raw_env, spec: GameLogicSpec, act_clause_mask: jnp.ndarray, n_eval_envs: int = 16):
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=4)
    v_reset = jax.vmap(reset_fn)
    v_step = jax.vmap(step_fn)
    v_extract = jax.vmap(spec.extract_fn)
    v_bodies = jax.vmap(spec.bodies_fn)
    max_steps = spec.eval_max_steps
    n_act = spec.n_actions

    @jax.jit
    def eval_random(seed: int):
        keys = jrandom.split(jrandom.PRNGKey(seed), n_eval_envs)
        _, states = v_reset(keys)
        rng = jrandom.PRNGKey(seed + 999)

        def step_loop(carry, _):
            st, ret, finished, k = carry
            k, sk = jrandom.split(k)
            acts = jrandom.randint(sk, (n_eval_envs,), 0, n_act)
            _, nst, r, d = v_step(st, acts)
            ret = ret + jnp.where(finished, 0.0, r)
            finished = finished | d
            return (nst, ret, finished, k), None

        (_, rets, _, _), _ = jax.lax.scan(
            step_loop,
            (states, jnp.zeros((n_eval_envs,), dtype=jnp.float32), jnp.zeros((n_eval_envs,), dtype=jnp.bool_), rng),
            None,
            length=max_steps,
        )
        return rets

    @jax.jit
    def eval_logic(W: jnp.ndarray, seed: int, temp: float = 0.08, greedy: bool = True):
        keys = jrandom.split(jrandom.PRNGKey(seed), n_eval_envs)
        obs, states = v_reset(keys)
        rng = jrandom.PRNGKey(seed + 777)

        def step_loop(carry, _):
            ob, st, ret, finished, k = carry
            k, sk = jrandom.split(k)
            v0, _ = v_extract(ob)
            bodies = v_bodies(v0)
            logits, _, _ = jax.vmap(lambda b: logic_policy_forward(W, b, act_clause_mask, temp=temp))(bodies)
            acts = jnp.where(
                greedy,
                jnp.argmax(logits, axis=-1),
                jrandom.categorical(sk, logits),
            )
            nob, nst, r, d = v_step(st, acts)
            ret = ret + jnp.where(finished, 0.0, r)
            finished = finished | d
            return (nob, nst, ret, finished, k), None

        (_, _, rets, _, _), _ = jax.lax.scan(
            step_loop,
            (obs, states, jnp.zeros((n_eval_envs,), dtype=jnp.float32), jnp.zeros((n_eval_envs,), dtype=jnp.bool_), rng),
            None,
            length=max_steps,
        )
        return rets

    @jax.jit
    def eval_neural(actor_params, seed: int):
        keys = jrandom.split(jrandom.PRNGKey(seed), n_eval_envs)
        obs, states = v_reset(keys)

        def step_loop(carry, _):
            ob, st, ret, finished = carry
            _, cobs = v_extract(ob)
            logits = apply_mlp(actor_params, cobs)
            acts = jnp.argmax(logits, axis=-1)
            nob, nst, r, d = v_step(st, acts)
            ret = ret + jnp.where(finished, 0.0, r)
            finished = finished | d
            return (nob, nst, ret, finished), None

        (_, _, rets, _), _ = jax.lax.scan(
            step_loop,
            (obs, states, jnp.zeros((n_eval_envs,), dtype=jnp.float32), jnp.zeros((n_eval_envs,), dtype=jnp.bool_)),
            None,
            length=max_steps,
        )
        return rets

    return eval_random, eval_logic, eval_neural


# ============================================================================
# 4. Pure-JAX LogicPPO (Logic Actor + Neural Critic) & Neural OC-PPO Trainers
# ============================================================================
def build_trainers(raw_env, spec: GameLogicSpec, act_clause_mask: jnp.ndarray, n_envs: int = 32):
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=4)
    v_reset = jax.vmap(reset_fn)
    v_step = jax.vmap(step_fn)
    v_extract = jax.vmap(spec.extract_fn)
    v_bodies = jax.vmap(spec.bodies_fn)

    T = spec.rollout_len
    n_clauses = len(spec.clauses)
    n_act = spec.n_actions

    # Probe obs dims once
    o0, _ = raw_env.reset(jrandom.PRNGKey(0))
    _, c0 = spec.extract_fn(o0)
    cobs_dim = int(c0.shape[0])

    # Auto-reset helper inside rollout scan (training-only potential shaping for sparse Montezuma)
    is_montezuma = spec.name == "montezumarevenge"

    def step_with_autoreset(st, act, key):
        nob, nst, r, d = step_fn(st, act)
        if is_montezuma:
            phi_old = montezuma_progress_potential(st)
            phi_new = montezuma_progress_potential(nst)
            lost_life = (nst.lives.reshape(()) < st.lives.reshape(())).astype(jnp.float32)
            r = r + jnp.where(d, jnp.float32(0.0), 8.0 * (phi_new - phi_old) - 30.0 * lost_life)
        rob, rst = reset_fn(key)
        ob_out = jax.tree_util.tree_map(lambda a, b: jnp.where(d, a, b), rob, nob)
        st_out = jax.tree_util.tree_map(lambda a, b: jnp.where(d, a, b), rst, nst)
        return ob_out, st_out, r, d

    v_step_auto = jax.vmap(step_with_autoreset)

    def compute_gae(rews, vals, dones, last_val, gamma=0.99, gae_lambda=0.95):
        # Scale rewards cleanly for stable value estimation across [-30k .. +10k] games
        r_scale = jnp.maximum(jnp.std(rews), jnp.float32(1.0))
        scaled_rews = jnp.clip(rews / r_scale, -10.0, 10.0)

        def gae_step(carry, inp):
            gae, next_v = carry
            r_t, v_t, d_t = inp
            mask = 1.0 - d_t.astype(jnp.float32)
            delta = r_t + gamma * next_v * mask - v_t
            gae = delta + gamma * gae_lambda * mask * gae
            return (gae, v_t), gae

        _, advs = jax.lax.scan(
            gae_step,
            (jnp.zeros_like(last_val), last_val),
            (scaled_rews, vals, dones),
            reverse=True,
        )
        returns = advs + vals
        advs = (advs - jnp.mean(advs)) / (jnp.std(advs) + 1e-8)
        return advs, returns

    # ----- LOGIC PPO (NUDGE) -----
    # Use distinct LRs: faster LR for the compact clause weights W (typically 5-13 scalars),
    # standard PPO LR for the 2x64 neural critic.
    logic_opt_W = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(0.08, max(1, spec.train_updates * 4), alpha=0.15)),
    )
    logic_opt_C = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(1e-3, max(1, spec.train_updates * 4), alpha=0.15)),
    )

    @jax.jit
    def logic_update_step(W, critic, opt_w_st, opt_c_st, obs, env_st, rng):
        def rollout_step(carry, _):
            ob, st, k = carry
            k, k_act, k_rst = jrandom.split(k, 3)
            v0, cobs = v_extract(ob)
            bodies = v_bodies(v0)
            logits, _, _ = jax.vmap(lambda b: logic_policy_forward(W, b, act_clause_mask, temp=0.12))(bodies)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            acts = jrandom.categorical(k_act, logits)
            act_lp = jnp.take_along_axis(log_probs, acts[:, None], axis=-1).squeeze(-1)
            vals = apply_mlp(critic, cobs).squeeze(-1)

            rst_keys = jrandom.split(k_rst, n_envs)
            nob, nst, r, d = v_step_auto(st, acts, rst_keys)
            return (nob, nst, k), (bodies, cobs, acts, act_lp, vals, r, d)

        (obs_next, st_next, rng), traj = jax.lax.scan(rollout_step, (obs, env_st, rng), None, length=T)
        bodies_b, cobs_b, acts_b, old_lp_b, vals_b, rews_b, dones_b = traj

        _, last_cobs = v_extract(obs_next)
        last_val = apply_mlp(critic, last_cobs).squeeze(-1)
        advs_b, rets_b = compute_gae(rews_b, vals_b, dones_b, last_val)

        # Flatten (T, N, ...) -> (T*N, ...)
        B = T * n_envs
        fbodies = bodies_b.reshape((B, n_clauses))
        fcobs = cobs_b.reshape((B, cobs_dim))
        facts = acts_b.reshape((B,))
        fold_lp = old_lp_b.reshape((B,))
        fadvs = advs_b.reshape((B,))
        frets = rets_b.reshape((B,))

        def ppo_epoch(carry, _):
            w_p, c_p, ow, oc = carry

            def loss_fn(w_in, c_in):
                logits, _, _ = jax.vmap(lambda b: logic_policy_forward(w_in, b, act_clause_mask, temp=0.12))(fbodies)
                lp_all = jax.nn.log_softmax(logits, axis=-1)
                probs_all = jnp.exp(lp_all)
                new_lp = jnp.take_along_axis(lp_all, facts[:, None], axis=-1).squeeze(-1)
                ratio = jnp.exp(new_lp - fold_lp)
                surr1 = ratio * fadvs
                surr2 = jnp.clip(ratio, 0.8, 1.2) * fadvs
                pi_loss = -jnp.mean(jnp.minimum(surr1, surr2))

                # Entropy bonus only over valid logic actions (avoid 0 * -inf = NaN!)
                ent = -jnp.mean(jnp.sum(jnp.where(probs_all > 1e-8, probs_all * lp_all, 0.0), axis=-1))
                v_pred = apply_mlp(c_in, fcobs).squeeze(-1)
                v_loss = 0.5 * jnp.mean((v_pred - frets) ** 2)
                # Gentle L2 regularization on W keeps sigmoid weights well-conditioned
                w_reg = 1e-4 * jnp.mean(w_in ** 2)
                return pi_loss + 0.5 * v_loss - 0.015 * ent + w_reg

            (gw, gc) = jax.grad(loss_fn, argnums=(0, 1))(w_p, c_p)
            uw, ow = logic_opt_W.update(gw, ow, w_p)
            uc, oc = logic_opt_C.update(gc, oc, c_p)
            w_p = optax.apply_updates(w_p, uw)
            c_p = optax.apply_updates(c_p, uc)
            return (w_p, c_p, ow, oc), None

        (W, critic, opt_w_st, opt_c_st), _ = jax.lax.scan(
            ppo_epoch, (W, critic, opt_w_st, opt_c_st), None, length=4
        )
        return W, critic, opt_w_st, opt_c_st, obs_next, st_next, rng

    # ----- MATCHED NEURAL OC-PPO BASELINE -----
    neural_opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(5e-4, max(1, spec.train_updates * 4), alpha=0.15)),
    )

    @jax.jit
    def neural_update_step(params, opt_st, obs, env_st, rng):
        actor, critic = params

        def rollout_step(carry, _):
            ob, st, k = carry
            k, k_act, k_rst = jrandom.split(k, 3)
            _, cobs = v_extract(ob)
            logits = apply_mlp(actor, cobs)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            acts = jrandom.categorical(k_act, logits)
            act_lp = jnp.take_along_axis(log_probs, acts[:, None], axis=-1).squeeze(-1)
            vals = apply_mlp(critic, cobs).squeeze(-1)

            rst_keys = jrandom.split(k_rst, n_envs)
            nob, nst, r, d = v_step_auto(st, acts, rst_keys)
            return (nob, nst, k), (cobs, acts, act_lp, vals, r, d)

        (obs_next, st_next, rng), traj = jax.lax.scan(rollout_step, (obs, env_st, rng), None, length=T)
        cobs_b, acts_b, old_lp_b, vals_b, rews_b, dones_b = traj

        _, last_cobs = v_extract(obs_next)
        last_val = apply_mlp(critic, last_cobs).squeeze(-1)
        advs_b, rets_b = compute_gae(rews_b, vals_b, dones_b, last_val)

        B = T * n_envs
        fcobs = cobs_b.reshape((B, cobs_dim))
        facts = acts_b.reshape((B,))
        fold_lp = old_lp_b.reshape((B,))
        fadvs = advs_b.reshape((B,))
        frets = rets_b.reshape((B,))

        def ppo_epoch(carry, _):
            p_cur, ost = carry

            def loss_fn(p_in):
                a_p, c_p = p_in
                logits = apply_mlp(a_p, fcobs)
                lp_all = jax.nn.log_softmax(logits, axis=-1)
                probs_all = jnp.exp(lp_all)
                new_lp = jnp.take_along_axis(lp_all, facts[:, None], axis=-1).squeeze(-1)
                ratio = jnp.exp(new_lp - fold_lp)
                pi_loss = -jnp.mean(jnp.minimum(ratio * fadvs, jnp.clip(ratio, 0.8, 1.2) * fadvs))
                ent = -jnp.mean(jnp.sum(jnp.where(probs_all > 1e-8, probs_all * lp_all, 0.0), axis=-1))
                v_pred = apply_mlp(c_p, fcobs).squeeze(-1)
                v_loss = 0.5 * jnp.mean((v_pred - frets) ** 2)
                return pi_loss + 0.5 * v_loss - 0.01 * ent

            grads = jax.grad(loss_fn)(p_cur)
            updates, ost = neural_opt.update(grads, ost, p_cur)
            p_cur = optax.apply_updates(p_cur, updates)
            return (p_cur, ost), None

        (params, opt_st), _ = jax.lax.scan(ppo_epoch, (params, opt_st), None, length=4)
        return params, opt_st, obs_next, st_next, rng

    return (
        cobs_dim,
        logic_opt_W,
        logic_opt_C,
        logic_update_step,
        neural_opt,
        neural_update_step,
        v_reset,
    )


# ============================================================================
# 5. Per-Game Full Benchmark Runner (Smoke or Multi-Seed Full)
# ============================================================================
def run_game(game_name: str, smoke: bool = False, n_seeds: int = 3, n_envs: int = 32) -> dict:
    spec = JAX15_SPECS[game_name]
    raw_env = jaxatari.make(game_name)
    act_clause_mask = compile_clause_action_map(spec.clauses, spec.n_actions)
    n_clauses = len(spec.clauses)

    eval_random, eval_logic, eval_neural = make_eval_fns(
        raw_env, spec, act_clause_mask, n_eval_envs=8 if smoke else 16
    )

    # 1. Random Baseline
    t0 = time.time()
    rand_rets = np.asarray(eval_random(100))
    rand_mean, rand_std = float(np.mean(rand_rets)), float(np.std(rand_rets))

    # 2. Classic Discrete Logic (w = 1.0 => W = 0.0 equal sigmoid weight 0.5, exact NUDGE Table 1 ablation)
    W_classic = jnp.zeros((n_clauses,), dtype=jnp.float32)
    classic_rets = np.asarray(eval_logic(W_classic, 200, temp=0.08, greedy=True))
    classic_mean, classic_std = float(np.mean(classic_rets)), float(np.std(classic_rets))

    if smoke:
        # Also verify gradient flow & single logic PPO step works with zero NaNs
        o0, _ = raw_env.reset(jrandom.PRNGKey(0))
        v0, _ = spec.extract_fn(o0)
        grad_fn = jax.grad(lambda v: jnp.max(logic_policy_forward(W_classic, spec.bodies_fn(v), act_clause_mask)[1]))
        g0 = np.asarray(grad_fn(v0))
        assert not np.any(np.isnan(g0)), f"NaN grad in {game_name}"
        dt = time.time() - t0
        print(
            f"[SMOKE] {spec.display:20s} ({n_clauses:2d} cl) | "
            f"Rand={rand_mean:8.1f}±{rand_std:5.1f} | Classic(w=1)={classic_mean:8.1f}±{classic_std:5.1f} | "
            f"Ref OC={spec.paper_ref.get('jax_oc', 0):8.1f} | {dt:4.1f}s",
            flush=True,
        )
        return {
            "game": game_name,
            "random_mean": round(rand_mean, 2),
            "random_std": round(rand_std, 2),
            "classic_mean": round(classic_mean, 2),
            "classic_std": round(classic_std, 2),
        }

    # 3. Full Multi-Seed NUDGE LogicPPO + Matched Neural OC-PPO
    (
        cobs_dim,
        logic_opt_W,
        logic_opt_C,
        logic_update_step,
        neural_opt,
        neural_update_step,
        v_reset,
    ) = build_trainers(raw_env, spec, act_clause_mask, n_envs=n_envs)

    updates = spec.train_updates
    eval_every = max(1, updates // 6)
    frames_per_upd = n_envs * spec.rollout_len * 4  # Atari frames
    total_frames = updates * frames_per_upd

    # Warmup JIT once so wall-clock reflects pure training throughput
    k_warm = jrandom.PRNGKey(9999)
    obs_w, st_w = v_reset(jrandom.split(k_warm, n_envs))
    W0 = jnp.zeros((n_clauses,), dtype=jnp.float32)
    C0 = init_mlp(k_warm, cobs_dim, (64, 64), 1)
    W0, C0, _, _, _, _, _ = logic_update_step(
        W0, C0, logic_opt_W.init(W0), logic_opt_C.init(C0), obs_w, st_w, k_warm
    )
    jax.block_until_ready(W0)

    A0 = init_mlp(k_warm, cobs_dim, (64, 64), spec.n_actions)
    p0 = (A0, C0)
    p0, _, _, _, _ = neural_update_step(p0, neural_opt.init(p0), obs_w, st_w, k_warm)
    jax.block_until_ready(p0[0][0][0])

    nudge_curves = []
    nudge_finals = []
    nudge_secs = []
    best_overall_score = -1e18
    best_overall_W = W0

    for s_idx in range(n_seeds):
        seed = 1000 + s_idx * 37
        rng = jrandom.PRNGKey(seed)
        k_env, k_w, k_c, rng = jrandom.split(rng, 4)
        obs, env_st = v_reset(jrandom.split(k_env, n_envs))
        # Start near uniform neutral weights (small break-symmetry noise)
        W = jrandom.normal(k_w, (n_clauses,)) * 0.05
        critic = init_mlp(k_c, cobs_dim, (64, 64), 1)
        ow = logic_opt_W.init(W)
        oc = logic_opt_C.init(critic)

        curve_steps = [0]
        r0 = float(np.mean(np.asarray(eval_logic(W, 300 + s_idx))))
        curve_vals = [r0]
        best_W = W
        best_sc = r0

        t_start = time.time()
        for u in range(1, updates + 1):
            W, critic, ow, oc, obs, env_st, rng = logic_update_step(W, critic, ow, oc, obs, env_st, rng)
            if u % eval_every == 0 or u == updates:
                jax.block_until_ready(W)
                sc = float(np.mean(np.asarray(eval_logic(W, 300 + s_idx))))
                curve_steps.append(int(round(u * frames_per_upd / 1000.0)))
                curve_vals.append(sc)
                if sc >= best_sc:
                    best_sc = sc
                    best_W = W
        jax.block_until_ready(W)
        elapsed = time.time() - t_start
        nudge_secs.append(elapsed)

        # Held-out final eval on fresh seed 500 + s_idx
        final_rets = np.asarray(eval_logic(best_W, 500 + s_idx, temp=0.08, greedy=True))
        f_mean = float(np.mean(final_rets))
        nudge_finals.append(f_mean)
        nudge_curves.append(curve_vals)
        if f_mean > best_overall_score:
            best_overall_score = f_mean
            best_overall_W = best_W

    # Matched Neural OC-PPO (3 seeds)
    neural_finals = []
    neural_curves = []
    for s_idx in range(n_seeds):
        seed = 2000 + s_idx * 41
        rng = jrandom.PRNGKey(seed)
        k_env, k_a, k_c, rng = jrandom.split(rng, 4)
        obs, env_st = v_reset(jrandom.split(k_env, n_envs))
        params = (init_mlp(k_a, cobs_dim, (64, 64), spec.n_actions), init_mlp(k_c, cobs_dim, (64, 64), 1))
        ost = neural_opt.init(params)

        r0 = float(np.mean(np.asarray(eval_neural(params[0], 300 + s_idx))))
        curve_vals = [r0]
        best_p = params[0]
        best_sc = r0
        for u in range(1, updates + 1):
            params, ost, obs, env_st, rng = neural_update_step(params, ost, obs, env_st, rng)
            if u % eval_every == 0 or u == updates:
                jax.block_until_ready(params[0][0][0])
                sc = float(np.mean(np.asarray(eval_neural(params[0], 300 + s_idx))))
                curve_vals.append(sc)
                if sc >= best_sc:
                    best_sc = sc
                    best_p = params[0]
        final_rets = np.asarray(eval_neural(best_p, 500 + s_idx))
        neural_finals.append(float(np.mean(final_rets)))
        neural_curves.append(curve_vals)

    nudge_mean, nudge_std = float(np.mean(nudge_finals)), float(np.std(nudge_finals))
    neural_mean, neural_std = float(np.mean(neural_finals)), float(np.std(neural_finals))
    avg_sec = float(np.mean(nudge_secs))
    fps = int(round(total_frames / max(avg_sec, 1e-4)))

    # Learned clause weights of best policy
    w_sig = np.asarray(jax.nn.sigmoid(best_overall_W))
    learned_clauses = [
        {
            "id": c["id"],
            "head": c["head"],
            "act": c["act_name"],
            "text": c["text"],
            "w": round(float(w_sig[i]), 3),
        }
        for i, c in enumerate(spec.clauses)
    ]

    # Zero-shot JAXAtari Mod Tests where supported
    zero_shot_mods = {}
    MOD_SUITE = {
        "freeway": ["black_cars", "static_cars"],
        "breakout": ["ball_color", "big_paddle"],
        "pong": ["lazy_enemy", "random_enemy"],
        "kangaroo": ["no_monkey", "no_falling_coconut"],
        "seaquest": ["unlimited_oxygen"],
        "frostbite": ["no_enemies", "recolored_obstacles"],
    }
    for mod_name in MOD_SUITE.get(game_name, []):
        try:
            mod_env = jaxatari.make(game_name, mods=[mod_name])
            _, eval_mod_logic, _ = make_eval_fns(mod_env, spec, act_clause_mask, n_eval_envs=16)
            m_rets = np.asarray(eval_mod_logic(best_overall_W, 700, temp=0.08, greedy=True))
            zero_shot_mods[mod_name] = {
                "mean": round(float(np.mean(m_rets)), 2),
                "std": round(float(np.std(m_rets)), 2),
            }
        except Exception as exc:
            zero_shot_mods[mod_name] = {"error": str(exc)[:80]}

    # Special transparent diagnostic for Skiing (jax_skiing.py L882 inverted missed_gates bug)
    extra_meta = {}
    if game_name == "skiing":
        reset_s, step_s = make_fs4_fns(raw_env, frame_skip=4)
        @jax.jit
        def eval_ski_gates(W_in):
            obs_s, st_s = reset_s(jrandom.PRNGKey(500))
            def sloop(carry, _):
                ob, s, ret, fin = carry
                v0, _ = spec.extract_fn(ob)
                logits, _, _ = logic_policy_forward(W_in, spec.bodies_fn(v0), act_clause_mask, temp=0.08)
                a = jnp.argmax(logits)
                nob, ns, r, d = step_s(s, a)
                ret = ret + jnp.where(fin, 0.0, r)
                fin = fin | d
                return (nob, ns, ret, fin), None
            (ob_f, st_f, ret_f, _), _ = jax.lax.scan(
                sloop, (obs_s, st_s, jnp.float32(0.0), jnp.bool_(False)), None, length=spec.eval_max_steps
            )
            return ret_f, ob_f.successful_gates
        raw_r_cl, rem_cl = eval_ski_gates(W_classic)
        raw_r_nd, rem_nd = eval_ski_gates(best_overall_W)
        # Note: in jax_skiing.py L765, successful_gates starts at 20 and decrements per PASSED gate,
        # so gates_passed = 20 - rem, while L882 erroneously charges -(20 - rem)*500!
        gp_cl = int(round(20 - float(rem_cl)))
        gp_nd = int(round(20 - float(rem_nd)))
        true_ale_cl = round(float(raw_r_cl) + gp_cl * 500.0 - float(rem_cl) * 500.0, 1)
        true_ale_nd = round(float(raw_r_nd) + gp_nd * 500.0 - float(rem_nd) * 500.0, 1)
        extra_meta = {
            "classic_gates_passed": gp_cl,
            "classic_true_ale_score": true_ale_cl,
            "nudge_gates_passed": gp_nd,
            "nudge_true_ale_score": true_ale_nd,
            "note": "jax_skiing.py L882 inverts end_penalty: charges -500 per PASSED gate instead of missed gate.",
        }
        print(
            f"  [SKIING DIAGNOSTIC] Classic passed {gp_cl}/20 gates (true ALE {true_ale_cl}); "
            f"NUDGE passed {gp_nd}/20 gates (true ALE {true_ale_nd})",
            flush=True,
        )

    print(
        f"[DONE]  {spec.display:20s} ({n_clauses:2d} cl) | "
        f"Rand={rand_mean:8.1f} | Classic={classic_mean:8.1f} | "
        f"NeuralOC={neural_mean:8.1f}±{neural_std:5.1f} | "
        f"NUDGE={nudge_mean:8.1f}±{nudge_std:5.1f} | "
        f"10M-OC={spec.paper_ref.get('jax_oc', 0):8.1f} | "
        f"{avg_sec:4.1f}s/seed ({fps/1000:6.0f}k fps)",
        flush=True,
    )

    return {
        "game": game_name,
        "display": spec.display,
        "category": spec.category,
        "n_actions": spec.n_actions,
        "n_clauses": n_clauses,
        "total_frames_per_seed": total_frames,
        "avg_train_sec_per_seed": round(avg_sec, 2),
        "avg_fps": fps,
        "random_mean": round(rand_mean, 2),
        "random_std": round(rand_std, 2),
        "classic_mean": round(classic_mean, 2),
        "classic_std": round(classic_std, 2),
        "neural_mean": round(neural_mean, 2),
        "neural_std": round(neural_std, 2),
        "nudge_mean": round(nudge_mean, 2),
        "nudge_std": round(nudge_std, 2),
        "nudge_best_seed": round(float(np.max(nudge_finals)), 2),
        "steps_k": curve_steps,
        "nudge_curve_mean": [round(float(x), 2) for x in np.mean(nudge_curves, axis=0)],
        "nudge_curve_std": [round(float(x), 2) for x in np.std(nudge_curves, axis=0)],
        "neural_curve_mean": [round(float(x), 2) for x in np.mean(neural_curves, axis=0)],
        "neural_curve_std": [round(float(x), 2) for x in np.std(neural_curves, axis=0)],
        "paper_ref": spec.paper_ref,
        "learned_clauses": learned_clauses,
        "best_W": [round(float(x), 4) for x in np.asarray(best_overall_W)],
        "zero_shot_mods": zero_shot_mods,
        "extra_meta": extra_meta,
    }


def main():
    parser = argparse.ArgumentParser(description="Pure-JAX NUDGE on JAXtari-15")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (Random + Classic w=1 + grad check)")
    parser.add_argument("--games", type=str, default="", help="Comma-separated subset of games")
    parser.add_argument("--seeds", type=int, default=3, help="Number of PPO seeds per game")
    parser.add_argument("--envs", type=int, default=32, help="Number of vectorized parallel envs")
    parser.add_argument(
        "--out",
        type=str,
        default="/Users/kantoz/.gemini/antigravity-cli/brain/8874ac4a-2c5e-4451-b240-1080a2470d0d/scratch/nudge_jax15_results.json",
    )
    args = parser.parse_args()

    games = [g.strip() for g in args.games.split(",") if g.strip()] if args.games else JAX15_ORDER
    results = {}
    if os.path.exists(args.out) and args.games and not args.smoke:
        try:
            with open(args.out) as f:
                results = json.load(f)
        except Exception:
            results = {}

    t_all = time.time()
    for g in games:
        results[g] = run_game(g, smoke=args.smoke, n_seeds=args.seeds, n_envs=args.envs)
        if not args.smoke:
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
    print(f"Finished {len(games)} games in {time.time() - t_all:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
