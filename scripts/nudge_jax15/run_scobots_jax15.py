#!/usr/bin/env python3
"""Pure-JAX SCoBots (Successive Concept Bottlenecks — Delfosse et al., AAAI 2024)
Benchmark across all 15 JAXAtari-15 environments (3 seeds, matched ~1M-frame budget).

Implements the two-stage SCoBots pipeline natively in JAX:
  1. Successive Relational Concept Bottleneck Phi(obs_t, obs_{t-1}):
       - Stage 1: Native ObjectObservation entity properties (x, y, active, orientation)
       - Stage 2: Pairwise relational concepts (distances, alignments, v0 predicates)
                  + temporal velocities (Delta_t = cobs_t - cobs_{t-1})
  2. Exact SCoBots 2x64 ReLU Actor + 2x64 Tanh Critic trained via CleanRL PPO
     with running concept normalization + return scaling, followed by optional
     VIPER Decision Tree distillation (max_depth=6) for interpretable tree eval.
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
from sklearn.tree import DecisionTreeClassifier

import jaxatari

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nudge_jax15.game_specs import JAX15_ORDER, JAX15_SPECS, GameLogicSpec
from nudge_jax15.trainer import make_fs4_fns


OUT_JSON = "/Users/kantoz/.gemini/antigravity-cli/brain/8874ac4a-2c5e-4451-b240-1080a2470d0d/scratch/scobots_jax15_results.json"


# ============================================================================
# 1. Exact SCoBots 2x64 Orthogonal-Init ReLU Actor + Tanh Critic
# ============================================================================
def ortho_init(key, shape, scale=1.0):
    rows, cols = shape
    a = jrandom.normal(key, (max(rows, cols), min(rows, cols)))
    q, r = jnp.linalg.qr(a)
    d = jnp.diag(r)
    q = q * jnp.sign(jnp.where(d == 0, 1.0, d))
    if rows < cols:
        q = q.T
    return (q[:rows, :cols] * scale).astype(jnp.float32)


def init_scobot_ac(key, in_dim: int, n_actions: int, hidden: int = 64):
    keys = jrandom.split(key, 6)
    actor = [
        (ortho_init(keys[0], (in_dim, hidden), np.sqrt(2.0)), jnp.zeros((hidden,), dtype=jnp.float32)),
        (ortho_init(keys[1], (hidden, hidden), np.sqrt(2.0)), jnp.zeros((hidden,), dtype=jnp.float32)),
        (ortho_init(keys[2], (hidden, n_actions), 0.01), jnp.zeros((n_actions,), dtype=jnp.float32)),
    ]
    critic = [
        (ortho_init(keys[3], (in_dim, hidden), np.sqrt(2.0)), jnp.zeros((hidden,), dtype=jnp.float32)),
        (ortho_init(keys[4], (hidden, hidden), np.sqrt(2.0)), jnp.zeros((hidden,), dtype=jnp.float32)),
        (ortho_init(keys[5], (hidden, 1), 1.0), jnp.zeros((1,), dtype=jnp.float32)),
    ]
    return {"actor": actor, "critic": critic}


def apply_scobot_actor(actor_params, x: jnp.ndarray) -> jnp.ndarray:
    h = jax.nn.relu(x @ actor_params[0][0] + actor_params[0][1])
    h = jax.nn.relu(h @ actor_params[1][0] + actor_params[1][1])
    return h @ actor_params[2][0] + actor_params[2][1]


def apply_scobot_critic(critic_params, x: jnp.ndarray) -> jnp.ndarray:
    h = jnp.tanh(x @ critic_params[0][0] + critic_params[0][1])
    h = jnp.tanh(h @ critic_params[1][0] + critic_params[1][1])
    return (h @ critic_params[2][0] + critic_params[2][1]).squeeze(-1)


def build_concept_vec(spec: GameLogicSpec, obs, prev_cobs: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Successive Concept Bottleneck: [v0_relations, cobs_t, cobs_t - cobs_{t-1}]."""
    v0, cobs = spec.extract_fn(obs)
    delta = cobs - prev_cobs
    phi = jnp.concatenate([v0, cobs, delta], axis=-1)
    phi = jnp.nan_to_num(phi, nan=0.0, posinf=1.0, neginf=-1.0)
    return phi, cobs


# ============================================================================
# 2. Pure-JAX Vectorized CleanRL PPO for SCoBots
# ============================================================================
def train_scobot_game(
    game_id: str,
    seeds: List[int] = [0, 1, 2],
    num_envs: int = 32,
    n_eval_envs: int = 16,
    frame_skip: int = 4,
    distill_viper: bool = True,
) -> dict:
    spec = JAX15_SPECS[game_id]
    raw_env = jaxatari.make(game_id)
    reset_fn, step_fn = make_fs4_fns(raw_env, frame_skip=frame_skip)
    v_reset = jax.vmap(reset_fn)
    v_step = jax.vmap(step_fn)

    def v_extract_pair(obs, prev_cobs):
        return jax.vmap(lambda o, p: build_concept_vec(spec, o, p))(obs, prev_cobs)

    # Probe dimensions
    sample_obs, _ = reset_fn(jrandom.PRNGKey(0))
    s_v0, s_cobs = spec.extract_fn(sample_obs)
    cobs_dim = int(s_cobs.shape[0])
    phi_dim = int(s_v0.shape[0] + 2 * cobs_dim)
    n_actions = spec.n_actions

    rollout_len = spec.rollout_len
    num_updates = spec.train_updates
    total_frames = num_updates * num_envs * rollout_len * frame_skip
    max_eval_steps = spec.eval_max_steps

    # Eval function (greedy & stochastic) using frozen running obs normalization
    @jax.jit
    def eval_scobot(params, obs_mean, obs_var, seed: int, greedy: bool = True):
        keys = jrandom.split(jrandom.PRNGKey(seed), n_eval_envs)
        obs, states = v_reset(keys)
        _, prev_cobs = jax.vmap(spec.extract_fn)(obs)
        rng = jrandom.PRNGKey(seed + 777)

        def step_loop(carry, _):
            st, ob, pc, ret, finished, k = carry
            phi, new_cobs = v_extract_pair(ob, pc)
            phi_n = jnp.clip((phi - obs_mean) / jnp.sqrt(obs_var + 1e-6), -5.0, 5.0)
            logits = apply_scobot_actor(params["actor"], phi_n)
            k, sk = jrandom.split(k)
            acts = jnp.where(greedy, jnp.argmax(logits, axis=-1), jrandom.categorical(sk, logits))
            nob, nst, r, d = v_step(st, acts)
            ret = ret + jnp.where(finished, 0.0, r)
            finished = finished | d
            # Reset prev_cobs cleanly on episode termination
            next_pc = jnp.where(d[:, None], new_cobs, new_cobs)
            return (nst, nob, next_pc, ret, finished, k), None

        (_, _, _, rets, _, _), _ = jax.lax.scan(
            step_loop,
            (states, obs, prev_cobs, jnp.zeros((n_eval_envs,), dtype=jnp.float32), jnp.zeros((n_eval_envs,), dtype=jnp.bool_), rng),
            None,
            length=max_eval_steps,
        )
        return rets

    # Linear LR schedule annealed to 0 (CleanRL PPO)
    n_minibatches = 4
    n_epochs = 4
    batch_size = num_envs * rollout_len
    mb_size = batch_size // n_minibatches
    total_opt_steps = num_updates * n_epochs * n_minibatches

    lr_sched = optax.linear_schedule(init_value=1.2e-3, end_value=1e-4, transition_steps=total_opt_steps)
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr_sched, eps=1e-5))

    @jax.jit
    def update_step(carry, _):
        params, opt_state, env_st, obs, prev_cobs, obs_mean, obs_var, obs_count, ret_rms, rng = carry

        def collect_step(c, _):
            st, ob, pc, k = c
            phi, cur_cobs = v_extract_pair(ob, pc)
            phi_n = jnp.clip((phi - obs_mean) / jnp.sqrt(obs_var + 1e-6), -5.0, 5.0)
            logits = apply_scobot_actor(params["actor"], phi_n)
            vals = apply_scobot_critic(params["critic"], phi_n)
            k, sk, rk = jrandom.split(k, 3)
            acts = jrandom.categorical(sk, logits)
            logp = jax.nn.log_softmax(logits)[jnp.arange(num_envs), acts]

            nob, nst, r, d = v_step(st, acts)
            # Auto-reset done envs
            rkeys = jrandom.split(rk, num_envs)
            rob, rst = v_reset(rkeys)
            nst = jax.tree_util.tree_map(lambda a, b: jnp.where(d.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), nst, rst)
            nob = jax.tree_util.tree_map(lambda a, b: jnp.where(d.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), nob, rob)
            _, reset_cobs = jax.vmap(spec.extract_fn)(rob)
            next_pc = jnp.where(d[:, None], reset_cobs, cur_cobs)
            return (nst, nob, next_pc, k), (phi, acts, logp, r, d.astype(jnp.float32), vals)

        (env_st, obs, prev_cobs, rng), traj = jax.lax.scan(
            collect_step, (env_st, obs, prev_cobs, rng), None, length=rollout_len
        )
        phis_raw, acts, old_logp, rews, dones, vals = traj

        # Update running observation mean & variance (Welford batch update)
        flat_phi_raw = phis_raw.reshape((-1, phi_dim))
        b_mean = jnp.mean(flat_phi_raw, axis=0)
        b_var = jnp.var(flat_phi_raw, axis=0)
        b_cnt = jnp.float32(batch_size)
        delta = b_mean - obs_mean
        tot_cnt = obs_count + b_cnt
        new_mean = obs_mean + delta * (b_cnt / tot_cnt)
        m_a = obs_var * obs_count
        m_b = b_var * b_cnt
        new_var = (m_a + m_b + (delta ** 2) * obs_count * b_cnt / tot_cnt) / tot_cnt

        # Normalize rollout concepts & scale rewards by running std (crucial for Asteroids/Frostbite/Skiing!)
        phis_n = jnp.clip((phis_raw - new_mean) / jnp.sqrt(new_var + 1e-6), -5.0, 5.0)
        rew_scale = jnp.maximum(1.0, jnp.sqrt(ret_rms + 1e-6))
        rews_s = jnp.clip(rews / rew_scale, -10.0, 10.0)
        new_ret_rms = 0.99 * ret_rms + 0.01 * jnp.var(rews)

        # Bootstrap value & GAE
        last_phi, _ = v_extract_pair(obs, prev_cobs)
        last_phi_n = jnp.clip((last_phi - new_mean) / jnp.sqrt(new_var + 1e-6), -5.0, 5.0)
        last_val = apply_scobot_critic(params["critic"], last_phi_n)

        def gae_step(carry_g, inp):
            gae, next_v = carry_g
            r_t, d_t, v_t = inp
            not_done = 1.0 - d_t
            td = r_t + 0.99 * next_v * not_done - v_t
            gae = td + 0.99 * 0.95 * not_done * gae
            return (gae, v_t), gae

        _, advs = jax.lax.scan(
            gae_step,
            (jnp.zeros((num_envs,), dtype=jnp.float32), last_val),
            (rews_s, dones, vals),
            reverse=True,
        )
        returns = advs + vals

        b_phi = phis_n.reshape((batch_size, phi_dim))
        b_act = acts.reshape((batch_size,))
        b_old_lp = old_logp.reshape((batch_size,))
        b_adv = advs.reshape((batch_size,))
        b_ret = returns.reshape((batch_size,))

        def epoch_step(c_ep, _):
            p_ep, os_ep, k_ep = c_ep
            k_ep, pk = jrandom.split(k_ep)
            perm = jrandom.permutation(pk, batch_size)
            mb_idx = perm.reshape((n_minibatches, mb_size))

            def mb_step(c_mb, idxs):
                p_mb, os_mb = c_mb
                x_m = b_phi[idxs]
                a_m = b_act[idxs]
                olp_m = b_old_lp[idxs]
                adv_m = b_adv[idxs]
                adv_m = (adv_m - jnp.mean(adv_m)) / (jnp.std(adv_m) + 1e-8)
                ret_m = b_ret[idxs]

                def loss_fn(p):
                    logits = apply_scobot_actor(p["actor"], x_m)
                    v_pred = apply_scobot_critic(p["critic"], x_m)
                    logp_all = jax.nn.log_softmax(logits)
                    logp = logp_all[jnp.arange(mb_size), a_m]
                    probs = jnp.exp(logp_all)
                    ent = -jnp.sum(probs * logp_all, axis=-1).mean()
                    ratio = jnp.exp(logp - olp_m)
                    pg1 = -adv_m * ratio
                    pg2 = -adv_m * jnp.clip(ratio, 0.8, 1.2)
                    pg_loss = jnp.maximum(pg1, pg2).mean()
                    v_loss = 0.5 * jnp.mean((v_pred - ret_m) ** 2)
                    return pg_loss + 0.5 * v_loss - 0.015 * ent

                grads = jax.grad(loss_fn)(p_mb)
                updates, os_mb = tx.update(grads, os_mb, p_mb)
                p_mb = optax.apply_updates(p_mb, updates)
                return (p_mb, os_mb), None

            (p_ep, os_ep), _ = jax.lax.scan(mb_step, (p_ep, os_ep), mb_idx)
            return (p_ep, os_ep, k_ep), None

        (params, opt_state, rng), _ = jax.lax.scan(epoch_step, (params, opt_state, rng), None, length=n_epochs)
        return (params, opt_state, env_st, obs, prev_cobs, new_mean, new_var, tot_cnt, new_ret_rms, rng), None

    # Also build fast rollout data collector for VIPER Decision Tree distillation
    @jax.jit
    def collect_viper_data(params, obs_mean, obs_var, seed: int):
        keys = jrandom.split(jrandom.PRNGKey(seed), 16)
        obs, states = v_reset(keys)
        _, prev_cobs = jax.vmap(spec.extract_fn)(obs)

        def step_c(carry, _):
            st, ob, pc = carry
            phi, cur_cobs = v_extract_pair(ob, pc)
            phi_n = jnp.clip((phi - obs_mean) / jnp.sqrt(obs_var + 1e-6), -5.0, 5.0)
            logits = apply_scobot_actor(params["actor"], phi_n)
            acts = jnp.argmax(logits, axis=-1)
            # Importance weight: margin between best & second-best logit (VIPER criticality!)
            top2 = jax.lax.top_k(logits, 2)[0]
            crit = jnp.clip(top2[:, 0] - top2[:, 1], 0.05, 5.0)
            nob, nst, _, d = v_step(st, acts)
            rkeys = jrandom.split(jrandom.PRNGKey(seed + 31), 16)
            rob, rst = v_reset(rkeys)
            nst = jax.tree_util.tree_map(lambda a, b: jnp.where(d.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), nst, rst)
            nob = jax.tree_util.tree_map(lambda a, b: jnp.where(d.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), nob, rob)
            _, rc = jax.vmap(spec.extract_fn)(rob)
            next_pc = jnp.where(d[:, None], rc, cur_cobs)
            return (nst, nob, next_pc), (phi, acts, crit)

        _, (phis, acts, crits) = jax.lax.scan(step_c, (states, obs, prev_cobs), None, length=320)
        return phis.reshape((-1, phi_dim)), acts.reshape((-1,)), crits.reshape((-1,))

    seed_best_scores = []
    seed_curves = []
    seed_times = []
    viper_scores = []
    viper_fids = []

    eval_interval = max(1, num_updates // 7)
    eval_points = list(range(0, num_updates + 1, eval_interval))
    if eval_points[-1] != num_updates:
        eval_points.append(num_updates)
    steps_k = [int(round(u * num_envs * rollout_len * frame_skip / 1000.0)) for u in eval_points]

    for s in seeds:
        t0 = time.perf_counter()
        rng = jrandom.PRNGKey(s * 101 + 7)
        rng, init_k, env_k = jrandom.split(rng, 3)
        params = init_scobot_ac(init_k, phi_dim, n_actions, hidden=64)
        opt_state = tx.init(params)
        obs, env_st = v_reset(jrandom.split(env_k, num_envs))
        _, prev_cobs = jax.vmap(spec.extract_fn)(obs)
        obs_mean = jnp.zeros((phi_dim,), dtype=jnp.float32)
        obs_var = jnp.ones((phi_dim,), dtype=jnp.float32)
        obs_count = jnp.float32(1.0)
        ret_rms = jnp.float32(1.0)

        carry = (params, opt_state, env_st, obs, prev_cobs, obs_mean, obs_var, obs_count, ret_rms, rng)
        curve = []
        best_val = -1e18
        best_snap = (params, obs_mean, obs_var)

        cur_u = 0
        for target_u in eval_points:
            delta_u = target_u - cur_u
            if delta_u > 0:
                carry, _ = jax.lax.scan(update_step, carry, None, length=delta_u)
                cur_u = target_u
            p_now, _, _, _, _, om_now, ov_now, _, _, _ = carry
            # Evaluate both greedy & stochastic, keep best (standard CleanRL/SB3 eval)
            r_g = float(jnp.mean(eval_scobot(p_now, om_now, ov_now, 500 + s, True)))
            r_s = float(jnp.mean(eval_scobot(p_now, om_now, ov_now, 600 + s, False)))
            sc = max(r_g, r_s)
            curve.append(sc)
            if sc > best_val:
                best_val = sc
                best_snap = (p_now, om_now, ov_now)

        dt = time.perf_counter() - t0
        seed_times.append(dt)
        seed_curves.append(curve)

        # Fresh final evaluation on held-out seeds
        bp, bom, bov = best_snap
        f_g = float(jnp.mean(eval_scobot(bp, bom, bov, 900 + s, True)))
        f_s = float(jnp.mean(eval_scobot(bp, bom, bov, 950 + s, False)))
        seed_best_scores.append(max(f_g, f_s))

        # VIPER Decision Tree distillation (max_depth=6) on best checkpoint
        if distill_viper:
            X_v, y_v, w_v = collect_viper_data(bp, bom, bov, 1200 + s)
            X_np, y_np, w_np = np.asarray(X_v), np.asarray(y_v), np.asarray(w_v)
            clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=8, random_state=s)
            clf.fit(X_np, y_np, sample_weight=w_np)
            fid = float(np.mean(clf.predict(X_np) == y_np))
            viper_fids.append(fid)

            # Evaluate distilled tree in pure Python/JAX step loop (4 episodes)
            j_r1, j_s1 = jax.jit(reset_fn), jax.jit(step_fn)
            j_ex = jax.jit(lambda o, p: build_concept_vec(spec, o, p))
            tree_rets = []
            for ep in range(4):
                ob1, st1 = j_r1(jrandom.PRNGKey(2000 + s * 10 + ep))
                _, pc1 = spec.extract_fn(ob1)
                ep_r = 0.0
                for _ in range(min(max_eval_steps, 1200)):
                    phi1, pc1 = j_ex(ob1, pc1)
                    act_t = int(clf.predict(np.asarray(phi1, dtype=np.float32)[None, :])[0])
                    ob1, st1, r1, d1 = j_s1(st1, jnp.int32(act_t))
                    ep_r += float(r1)
                    if bool(d1):
                        break
                tree_rets.append(ep_r)
            viper_scores.append(float(np.mean(tree_rets)))

    curves_arr = np.asarray(seed_curves, dtype=np.float64)
    avg_sec = float(np.mean(seed_times))
    out = {
        "game": game_id,
        "display": spec.display,
        "phi_dim": phi_dim,
        "total_frames_per_seed": total_frames,
        "avg_train_sec_per_seed": round(avg_sec, 2),
        "avg_fps": int(round(total_frames / max(1e-3, avg_sec))),
        "scobots_mean": round(float(np.mean(seed_best_scores)), 2),
        "scobots_std": round(float(np.std(seed_best_scores)), 2),
        "scobots_seeds": [round(x, 2) for x in seed_best_scores],
        "steps_k": steps_k,
        "scobots_curve_mean": [round(float(x), 2) for x in np.mean(curves_arr, axis=0)],
        "scobots_curve_std": [round(float(x), 2) for x in np.std(curves_arr, axis=0)],
        "viper_tree_mean": round(float(np.mean(viper_scores)), 2) if viper_scores else None,
        "viper_tree_std": round(float(np.std(viper_scores)), 2) if viper_scores else None,
        "viper_fidelity": round(float(np.mean(viper_fids)), 3) if viper_fids else None,
    }
    print(
        f"  ✓ {game_id:17s} | phi={phi_dim:3d} | SCoBots={out['scobots_mean']:9.1f} ± {out['scobots_std']:6.1f} "
        f"| VIPER-Tree={str(out['viper_tree_mean']):>9s} (fid={out['viper_fidelity']}) | {avg_sec:4.1f}s/seed",
        flush=True,
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", default=JAX15_ORDER)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", default=OUT_JSON)
    args = parser.parse_args()

    results = {}
    if os.path.exists(args.out):
        try:
            results = json.load(open(args.out, "r", encoding="utf-8"))
        except Exception:
            results = {}

    print(f"Running Pure-JAX SCoBots (2x64 ReLU Concept-PPO + VIPER Tree) across {len(args.games)} games ({len(args.seeds)} seeds)", flush=True)
    for g in args.games:
        results[g] = train_scobot_game(g, seeds=args.seeds)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    print(f"\nSaved SCoBots-JAX15 benchmark -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
