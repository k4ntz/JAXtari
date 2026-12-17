"""Downstream Concept-Bottleneck RL Evaluation on JAXAtari Boxing & Pong.

Reproduces ECML/PKDD 2023 MOC Table 2 in pure JAX:
  1. Train an object-centric MLP policy (pure-JAX vectorized PPO) on exact
     ground-truth JAXAtari object coordinates (`Info*`) across 3 seeds.
  2. Freeze those exact policies and evaluate them ZERO-SHOT on unmodified
     JAXAtari episodes when object coordinates are replaced by raw-pixel
     detections + 16-shot RidgeClassifier labels from:
       - SPACE (baseline)
       - SPACE + MOC (w/o OC)
       - SPACE + MOC (full)
     plus Random baseline and Info* oracle ceiling.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import flax.linen as nn
import flax.serialization as flax_ser
import jax
import jax.numpy as jnp
import jaxatari
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import SpaceMOC

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"


# ==============================================================================
# Object Feature Extraction (Pure-JAX GT & Zero-Shot Pixel Detector)
# ==============================================================================

def extract_gt_coords_jax(game: str, obs) -> jnp.ndarray:
    """Extract normalized [0, 1] object centers directly from JAXAtari ObjectObservation."""
    H, W = 210.0, 160.0
    if game == "pong":
        px = (obs.player.x.astype(jnp.float32) + 0.5 * obs.player.width.astype(jnp.float32)) / W
        py = (obs.player.y.astype(jnp.float32) + 0.5 * obs.player.height.astype(jnp.float32)) / H
        ex = (obs.enemy.x.astype(jnp.float32) + 0.5 * obs.enemy.width.astype(jnp.float32)) / W
        ey = (obs.enemy.y.astype(jnp.float32) + 0.5 * obs.enemy.height.astype(jnp.float32)) / H
        b_act = obs.ball.active > 0
        bx = jnp.where(b_act, (obs.ball.x.astype(jnp.float32) + 0.5 * obs.ball.width.astype(jnp.float32)) / W, 0.5)
        by = jnp.where(b_act, (obs.ball.y.astype(jnp.float32) + 0.5 * obs.ball.height.astype(jnp.float32)) / H, 0.5)
        return jnp.array([px, py, ex, ey, bx, by], dtype=jnp.float32)
    elif game == "boxing":
        lx = (obs.left_boxer.x.astype(jnp.float32) + 0.5 * obs.left_boxer.width.astype(jnp.float32)) / W
        ly = (obs.left_boxer.y.astype(jnp.float32) + 0.5 * obs.left_boxer.height.astype(jnp.float32)) / H
        rx = (obs.right_boxer.x.astype(jnp.float32) + 0.5 * obs.right_boxer.width.astype(jnp.float32)) / W
        ry = (obs.right_boxer.y.astype(jnp.float32) + 0.5 * obs.right_boxer.height.astype(jnp.float32)) / H
        return jnp.array([lx, ly, rx, ry], dtype=jnp.float32)
    raise ValueError(f"Unsupported RL game: {game}")


def build_feature_vec(game: str, cur: jnp.ndarray, prev: jnp.ndarray) -> jnp.ndarray:
    """Concatenate [cur_coords, prev_coords, relative_deltas, velocities]."""
    if game == "pong":
        # cur: [px, py, ex, ey, bx, by]
        rel = jnp.array([
            cur[4] - cur[0],
            cur[5] - cur[1],
            cur[4] - prev[4],
            cur[5] - prev[5],
        ], dtype=jnp.float32)
        return jnp.concatenate([cur, prev, rel], axis=-1)
    elif game == "boxing":
        # cur: [lx, ly, rx, ry]
        rel = jnp.array([
            cur[2] - cur[0],
            cur[3] - cur[1],
            cur[0] - prev[0],
            cur[1] - prev[1],
        ], dtype=jnp.float32)
        return jnp.concatenate([cur, prev, rel], axis=-1)
    raise ValueError(game)


class ActorCriticMLP(nn.Module):
    action_dim: int
    hidden: int = 64

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        h = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0))(x))
        h = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0))(h))
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(h)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(h)[..., 0]
        return logits, value


# ==============================================================================
# Pure-JAX Vectorized PPO Training on Info* GT Coordinates
# ==============================================================================

def train_info_star_ppo(
    game: str,
    seed: int = 0,
    num_envs: int = 64,
    num_steps: int = 64,
    num_updates: int = 380,
    frame_skip: int = 4,
    lr: float = 3e-4,
) -> Tuple[ActorCriticMLP, Dict, float]:
    """Train a strong concept-bottleneck MLP PPO agent on exact Info* coordinates."""
    env = jaxatari.make(game)
    n_actions = env.action_space().n
    feat_dim = 16 if game == "pong" else 12
    coord_dim = 6 if game == "pong" else 4
    model = ActorCriticMLP(action_dim=n_actions, hidden=64)

    def env_step_skip(state, action):
        def body(carry, _):
            st, r_acc, d_acc = carry
            obs, st_n, r, d, _ = env.step(st, action)
            return (st_n, r_acc + r.astype(jnp.float32), d_acc | d), obs

        (st_f, r_tot, d_tot), obs_seq = jax.lax.scan(body, (state, jnp.float32(0.0), jnp.bool_(False)), None, length=frame_skip)
        last_obs = jax.tree.map(lambda x: x[-1], obs_seq)
        return last_obs, st_f, r_tot, d_tot

    def reset_one(key):
        obs, st = env.reset(key)
        # Fire once on Pong to serve cleanly
        if game == "pong":
            obs, st, _, _ = env_step_skip(st, jnp.int32(1))
        coords = extract_gt_coords_jax(game, obs)
        return st, coords, coords

    def step_one(carry, action, rkey):
        st, prev_c = carry
        obs, st_n, r, d = env_step_skip(st, action)
        cur_c = extract_gt_coords_jax(game, obs)
        # Auto-reset finished envs
        st_r, cr_r, pr_r = reset_one(rkey)
        st_out = jax.tree.map(lambda a, b: jnp.where(d, a, b), st_r, st_n)
        cur_out = jnp.where(d, cr_r, cur_c)
        prev_out = jnp.where(d, pr_r, cur_c)
        feat = build_feature_vec(game, cur_out, jnp.where(d, pr_r, prev_c))
        return (st_out, prev_out), feat, r, d

    key = jax.random.PRNGKey(seed * 313 + (17 if game == "pong" else 29))
    key, init_k, env_k = jax.random.split(key, 3)
    params = model.init(init_k, jnp.zeros((1, feat_dim)))
    sched = optax.linear_schedule(lr, lr * 0.1, num_updates * 4 * 4)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(sched))
    opt_state = opt.init(params)

    env_keys = jax.random.split(env_k, num_envs)
    states, cur_coords, prev_coords = jax.vmap(reset_one)(env_keys)
    feats = jax.vmap(lambda c, p: build_feature_vec(game, c, p))(cur_coords, prev_coords)

    @jax.jit
    def update_step(params, opt_state, states, prev_coords, feats, rng):
        def rollout_step(carry, _):
            st, pc, ft, rk = carry
            rk, ak, ek = jax.random.split(rk, 3)
            logits, val = model.apply(params, ft)
            act = jax.random.categorical(ak, logits)
            logp = jax.nn.log_softmax(logits)[jnp.arange(num_envs), act]
            ekeys = jax.random.split(ek, num_envs)
            (st_n, pc_n), ft_n, rew, done = jax.vmap(step_one)((st, pc), act, ekeys)
            return (st_n, pc_n, ft_n, rk), (ft, act, logp, val, rew, done)

        (states, prev_coords, feats, rng), traj = jax.lax.scan(
            rollout_step, (states, prev_coords, feats, rng), None, length=num_steps
        )
        obs_b, act_b, logp_b, val_b, rew_b, done_b = traj
        _, last_val = model.apply(params, feats)

        # GAE
        gamma, lam = 0.99, 0.95

        def gae_body(carry, x):
            gae, next_v = carry
            v, r, d = x
            delta = r + gamma * next_v * (1.0 - d.astype(jnp.float32)) - v
            gae = delta + gamma * lam * (1.0 - d.astype(jnp.float32)) * gae
            return (gae, v), gae

        _, adv_b = jax.lax.scan(
            gae_body,
            (jnp.zeros((num_envs,), dtype=jnp.float32), last_val),
            (val_b, rew_b, done_b),
            reverse=True,
        )
        ret_b = adv_b + val_b

        batch_size = num_steps * num_envs
        b_obs = obs_b.reshape(batch_size, feat_dim)
        b_act = act_b.reshape(batch_size)
        b_logp = logp_b.reshape(batch_size)
        b_adv = adv_b.reshape(batch_size)
        b_ret = ret_b.reshape(batch_size)
        b_adv = (b_adv - jnp.mean(b_adv)) / (jnp.std(b_adv) + 1e-8)

        n_minibatches = 4
        mb_size = batch_size // n_minibatches

        def epoch_body(carry, _):
            p, os_, rk = carry
            rk, pk = jax.random.split(rk)
            perm = jax.random.permutation(pk, batch_size).reshape(n_minibatches, mb_size)

            def mb_body(c2, idxs):
                p2, os2 = c2

                def loss_fn(par):
                    lg, v = model.apply(par, b_obs[idxs])
                    lp_all = jax.nn.log_softmax(lg)
                    lp = lp_all[jnp.arange(mb_size), b_act[idxs]]
                    ratio = jnp.exp(lp - b_logp[idxs])
                    adv_m = b_adv[idxs]
                    pg1 = -adv_m * ratio
                    pg2 = -adv_m * jnp.clip(ratio, 0.8, 1.2)
                    pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
                    v_loss = 0.5 * jnp.mean((v - b_ret[idxs]) ** 2)
                    probs = jax.nn.softmax(lg)
                    ent = -jnp.mean(jnp.sum(probs * lp_all, axis=-1))
                    return pg_loss + 0.5 * v_loss - 0.015 * ent

                loss, grads = jax.value_and_grad(loss_fn)(p2)
                upd, os2 = opt.update(grads, os2, p2)
                return (optax.apply_updates(p2, upd), os2), loss

            (p, os_), _ = jax.lax.scan(mb_body, (p, os_), perm)
            return (p, os_, rk), None

        (params, opt_state, rng), _ = jax.lax.scan(epoch_body, (params, opt_state, rng), None, length=4)
        return params, opt_state, states, prev_coords, feats, rng, jnp.sum(rew_b)

    t0 = time.time()
    for u in range(1, num_updates + 1):
        params, opt_state, states, prev_coords, feats, key, _ = update_step(
            params, opt_state, states, prev_coords, feats, key
        )
    jax.block_until_ready(params)
    elapsed = round(time.time() - t0, 1)
    return model, params, elapsed


# ==============================================================================
# Zero-Shot Policy Evaluation with GT vs Pixel-Based SPACE / SPACE+MOC Detectors
# ==============================================================================

def evaluate_policy_episodes(
    game: str,
    policy_model: ActorCriticMLP,
    policy_params: Dict,
    detector_kind: str,
    det_model: SpaceMOC | None = None,
    det_params: Dict | None = None,
    clf16_info: Dict | None = None,
    n_episodes: int = 5,
    frame_skip: int = 4,
    max_steps: int = 1600,
    seed: int = 0,
) -> List[float]:
    """Run n_episodes unmodified JAXAtari episodes in parallel (batched vmap for 5x speedup)."""
    env = jaxatari.make(game)
    n_actions = env.action_space().n
    reset_v = jax.jit(jax.vmap(env.reset))
    step_v = jax.jit(jax.vmap(env.step))
    render_v = jax.jit(jax.vmap(env.render))
    gt_v = jax.jit(jax.vmap(lambda o: extract_gt_coords_jax(game, o)))
    policy_fn = jax.jit(lambda p, x: policy_model.apply(p, x)[0])
    det_fn = jax.jit(lambda p, x: det_model.apply(p, x, jax.random.PRNGKey(0), train=False)) if det_model else None

    n_classes = 3 if game == "pong" else 2
    default_c = np.array([0.88, 0.5, 0.12, 0.5, 0.5, 0.5], dtype=np.float32) if game == "pong" else np.array([0.35, 0.5, 0.65, 0.5], dtype=np.float32)
    rng_np = np.random.default_rng(seed * 77 + 13)

    keys = jnp.stack([jax.random.PRNGKey(1000 * seed + ep) for ep in range(n_episodes)])
    obs, states = reset_v(keys)
    if game == "pong":
        fire_acts = jnp.ones((n_episodes,), dtype=jnp.int32)
        for _ in range(frame_skip):
            obs, states, _, _, _ = step_v(states, fire_acts)

    cur_c = np.tile(default_c[None, :], (n_episodes, 1))
    prev_c = cur_c.copy()
    ep_rets = np.zeros((n_episodes,), dtype=np.float64)
    finished = np.zeros((n_episodes,), dtype=bool)
    cap = 1000 if game == "boxing" else max_steps

    for step_i in range(cap):
        if np.all(finished):
            break
        if detector_kind == "random":
            acts = rng_np.integers(0, n_actions, size=n_episodes).astype(np.int32)
        else:
            if detector_kind == "info_star":
                cur_c = np.asarray(gt_v(obs), dtype=np.float32)
            else:
                imgs = np.asarray(render_v(states), dtype=np.uint8)
                im64 = np.stack([
                    cv2.resize(imgs[b], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    for b in range(n_episodes)
                ], axis=0)
                out = det_fn(det_params, jnp.asarray(im64))
                zp_b = np.asarray(out["z_pres_prob_k"][:, :, 0])
                zw_b = np.asarray(out["z_where_k"])
                zwh_b = np.asarray(out["z_what_mean_k"])
                next_c = cur_c.copy()
                clf_ok = bool(clf16_info and clf16_info.get("fitted", False))
                for b in range(n_episodes):
                    if finished[b]:
                        continue
                    active = zp_b[b] > 0.5
                    if np.any(active) and clf_ok:
                        act_zw = zw_b[b, active]
                        act_zp = zp_b[b, active]
                        act_zwh = zwh_b[b, active]
                        preds = clf16_info["clf"].predict(act_zwh)
                        best_conf = {c: -1.0 for c in range(n_classes)}
                        for idx_o, c_pred in enumerate(preds):
                            c_int = int(c_pred)
                            if 0 <= c_int < n_classes and float(act_zp[idx_o]) > best_conf[c_int]:
                                best_conf[c_int] = float(act_zp[idx_o])
                                next_c[b, 2 * c_int] = float((act_zw[idx_o, 2] + 1.0) * 0.5)
                                next_c[b, 2 * c_int + 1] = float((act_zw[idx_o, 3] + 1.0) * 0.5)
                    elif np.any(active):
                        next_c[b] = default_c
                cur_c = next_c

            if step_i == 0:
                prev_c = cur_c.copy()
            feats = jax.vmap(lambda c, p: build_feature_vec(game, c, p))(jnp.asarray(cur_c), jnp.asarray(prev_c))
            logits = np.asarray(policy_fn(policy_params, feats))
            acts = np.argmax(logits, axis=-1).astype(np.int32)
            prev_c = cur_c.copy()

        j_acts = jnp.asarray(acts)
        for _ in range(frame_skip):
            obs, states, r, d, _ = step_v(states, j_acts)
            r_np = np.asarray(r, dtype=np.float64)
            d_np = np.asarray(d, dtype=bool)
            ep_rets += np.where(finished, 0.0, r_np)
            finished |= d_np

    return [float(v) for v in ep_rets]


def run_rl_benchmark(games=("boxing", "pong"), seeds=(0, 1, 2), eval_episodes=5):
    rl_results: Dict[str, Dict] = {}

    for game in games:
        print(f"\n==================== DOWNSTREAM RL: {game.upper()} ====================", flush=True)
        det_model = SpaceMOC(G=16, K_fg=16, img_size=64, glimpse_size=12, z_what_dim=32, fg_sigma=0.15, bg_sigma=0.15)
        dummy_params = det_model.init(jax.random.PRNGKey(0), jnp.zeros((1, 64, 64, 3)), jax.random.PRNGKey(1), train=False)

        detectors = {}
        for mode in ["space", "space+m", "space+moc"]:
            p_path = CKPT_DIR / f"{game}_{mode.replace('+', '_')}_params.msgpack"
            c_path = CKPT_DIR / f"{game}_{mode.replace('+', '_')}_clf16.pkl"
            d_params = flax_ser.from_bytes(dummy_params, p_path.read_bytes())
            with open(c_path, "rb") as f:
                clf_info = pickle.load(f)
            detectors[mode] = (d_params, clf_info)
            print(f"  Loaded {mode:10s} ckpt | 16-shot fitted={clf_info.get('fitted')} test_acc={clf_info.get('acc_test', 0.0)*100:.1f}%", flush=True)

        per_method: Dict[str, List[float]] = {k: [] for k in ["random", "space", "space+m", "space+moc", "info_star"]}
        per_seed_means: Dict[str, List[float]] = {k: [] for k in per_method}

        lr_use = 1.5e-3 if game == "pong" else 2.0e-3
        num_updates = 550 if game == "pong" else 450
        for sd in seeds:
            p_model, p_params, tr_sec = train_info_star_ppo(
                game, seed=sd, num_envs=64, num_steps=128, num_updates=num_updates, lr=lr_use
            )
            info_rets = evaluate_policy_episodes(game, p_model, p_params, "info_star", n_episodes=eval_episodes, seed=sd)
            rand_rets = evaluate_policy_episodes(game, p_model, p_params, "random", n_episodes=eval_episodes, seed=sd)
            per_method["info_star"].extend(info_rets)
            per_seed_means["info_star"].append(float(np.mean(info_rets)))
            per_method["random"].extend(rand_rets)
            per_seed_means["random"].append(float(np.mean(rand_rets)))

            row_str = f"  [seed {sd} | PPO {tr_sec:4.1f}s] Info*={np.mean(info_rets):+6.2f} | Rand={np.mean(rand_rets):+6.2f}"
            for mode in ["space", "space+m", "space+moc"]:
                d_params, clf_info = detectors[mode]
                rets = evaluate_policy_episodes(
                    game, p_model, p_params, mode,
                    det_model=det_model, det_params=d_params, clf16_info=clf_info,
                    n_episodes=eval_episodes, seed=sd,
                )
                per_method[mode].extend(rets)
                per_seed_means[mode].append(float(np.mean(rets)))
                row_str += f" | {mode}={np.mean(rets):+6.2f}"
            print(row_str, flush=True)

        game_out = {}
        for k in ["random", "space", "space+m", "space+moc", "info_star"]:
            vals = per_method[k]
            s_means = per_seed_means[k]
            game_out[k] = {
                "mean": round(float(np.mean(vals)), 2),
                "std": round(float(np.std(vals)), 2),
                "seed_std": round(float(np.std(s_means)), 2),
                "best": round(float(np.max(s_means)), 2),
                "episodes": [round(float(v), 2) for v in vals],
            }
        rl_results[game] = game_out
        print(f"  Summary {game}: " + " | ".join(f"{k}={game_out[k]['mean']:+.2f} (best {game_out[k]['best']:+.2f})" for k in game_out), flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "moc_jax_rl.json").write_text(json.dumps(rl_results, indent=2))
    # Also attach into moc_jax_results.json if present
    main_path = RESULTS_DIR / "moc_jax_results.json"
    if main_path.exists():
        data = json.loads(main_path.read_text())
        data["downstream_rl"] = rl_results
        main_path.write_text(json.dumps(data, indent=2))
    print(f"\nSaved downstream RL results to {RESULTS_DIR / 'moc_jax_rl.json'}")


if __name__ == "__main__":
    run_rl_benchmark()
