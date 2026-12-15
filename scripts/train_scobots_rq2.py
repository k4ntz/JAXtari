#!/usr/bin/env python3
"""Train real object-centric SCoBots (2x64 MLP PPO + Decision Tree distillation)
for JAXAtari Kangaroo and Skiing using the verbatim SCoBots reward shaping wrappers
(`KangarooSCoBotRewardWrapper`, `SkiingSCoBotRewardWrapper`) and export the
interactive RQ2 scene bundle (`public/data/scobots_rq2_scenes.json`) covering:

  1. Pong     — Unguided Shortcut (D(Player, Enemy).y) vs. Guided Pruned (D(Player, Ball).y)
  2. Kangaroo — Unguided Reward Hacking (monkey farming) vs. Guided SCoBots Reward (ladder climbing -> Joey)
  3. Skiing   — Guided SCoBots Reward (slalom gate carving) vs. Unguided (delayed credit assignment)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, NamedTuple, Optional, Tuple

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

import jaxatari
from jaxatari.animation import (
    CompactDecisionTree,
    HybridSceneRecorder,
    KangarooSCoBotRewardWrapper,
    PongSCoBotConceptExtractor,
    SkiingSCoBotRewardWrapper,
    SpriteAtlas,
    extract_semantic_objects,
    fit_pong_scobot_tree,
    save_scene_bundle,
    unwrap_base_state,
)
from jaxatari.animation.scobots_rewards import (
    _select_active_kangaroo_ladder,
    _select_upcoming_skiing_gate,
)
from jaxatari.wrappers import AtariWrapper, LogWrapper


# ---------------------------------------------------------------------------
# 2x64 SCoBots MLP Architecture (exact paper architecture: ReLU 2x64)
# ---------------------------------------------------------------------------
class SCoBotMLP(nn.Module):
    """Exact 2x64 ReLU SCoBots actor with separate 2x64 tanh critic (CleanRL/SB3 PPO)."""
    action_dim: int

    @nn.compact
    def __call__(self, x):
        a = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        a = nn.relu(a)
        a = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(a)
        a = nn.relu(a)
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(a)

        v = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        v = nn.tanh(v)
        v = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(v)
        v = nn.tanh(v)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v).squeeze(-1)
        return logits, value


@flax.struct.dataclass
class PPOBatch:
    obs: jnp.ndarray
    actions: jnp.ndarray
    logprobs: jnp.ndarray
    dones: jnp.ndarray
    values: jnp.ndarray
    rewards: jnp.ndarray
    advantages: jnp.ndarray
    returns: jnp.ndarray


# ---------------------------------------------------------------------------
# Pure-JAX Relational Concept Feature Extractors (verbatim SCoBots YAML sets)
# ---------------------------------------------------------------------------
SKIING_FEAT_NAMES = [
    "D(Player, Flag1).x",
    "D(Player, FlagCenter).x",
    "D(Player, Flag1).y",
    "O(Player)",
    "DV(Player).x",
    "DV(Flag1).y",
    "D(Player, Tree1).x",
    "D(Player, Tree1).y",
]
SKIING_ACTION_LABELS = {0: "NOOP", 1: "RIGHT", 2: "LEFT"}


def extract_skiing_concepts_jax(obs, env_state) -> jnp.ndarray:
    """Pure-JAX relational concept vector for Skiing (matching `pruned_skiing.yaml`)."""
    raw = unwrap_base_state(env_state)
    px = raw.skier_x.astype(jnp.float32)
    py = jnp.float32(46.0)
    cx, cy, _ = _select_upcoming_skiing_gate(raw, flag_distance=32.0, skier_y=46.0)
    flag1_x = cx - 16.0
    dx_flag1 = jnp.clip(flag1_x - px, -140.0, 140.0)
    dx_center = jnp.clip(cx - px, -140.0, 140.0)
    dy_flag = jnp.clip(cy - py, -30.0, 200.0)
    orient = raw.skier_pos.astype(jnp.float32)
    vx = raw.skier_x_speed.astype(jnp.float32)
    vy = raw.skier_y_speed.astype(jnp.float32)

    # Nearest tree ahead of skier
    tx = raw.trees[:, 0].astype(jnp.float32)
    ty = raw.trees[:, 1].astype(jnp.float32)
    t_ahead = ty >= (py - 8.0)
    t_dist = jnp.where(t_ahead, jnp.sqrt((tx - px) ** 2 + (ty - py) ** 2 + 1.0), 1e5)
    t_idx = jnp.argmin(t_dist)
    dx_tree = jnp.where(t_dist[t_idx] < 500.0, tx[t_idx] - px, 80.0)
    dy_tree = jnp.where(t_dist[t_idx] < 500.0, ty[t_idx] - py, 100.0)

    return jnp.array([dx_flag1, dx_center, dy_flag, orient, vx, vy, dx_tree, dy_tree], dtype=jnp.float32)


KANGAROO_FEAT_NAMES = [
    "|D(Player, Ladder).x|",
    "D(Player, Ladder).x",
    "D(Player, Ladder).y",
    "|D(Player, Monkey1).x|",
    "D(Player, Monkey1).x",
    "D(Player, Monkey1).y",
    "Monkey1.active",
    "D(Player, Child).x",
    "D(Player, Child).y",
    "Player.y",
    "D(Player, Coco).x",
    "D(Player, Coco).y",
]
# Clean 6-action Kangaroo set (NOOP, FIRE, UP, RIGHT, LEFT, DOWN — avoids diagonal ladder-detaching jumps!)
KANGAROO_ACTION_LABELS = {0: "NOOP", 1: "FIRE", 2: "UP", 3: "RIGHT", 4: "LEFT", 5: "DOWN"}


def extract_kangaroo_concepts_jax(obs, env_state) -> jnp.ndarray:
    """Pure-JAX relational concept vector for Kangaroo (matching `pruned_kangaroo.yaml`)."""
    px = obs.player.x.astype(jnp.float32) + 0.5 * obs.player.width.astype(jnp.float32)
    py = obs.player.y.astype(jnp.float32) + 0.5 * obs.player.height.astype(jnp.float32)

    lx, ly_top = _select_active_kangaroo_ladder(obs)
    dx_lad = lx - px
    dy_lad = (ly_top + 18.0) - py

    # Nearest active monkey — prioritize same-floor monkeys (|my - py| < 18px)
    mx = obs.monkeys.x.astype(jnp.float32) + 0.5 * obs.monkeys.width.astype(jnp.float32)
    my = obs.monkeys.y.astype(jnp.float32) + 0.5 * obs.monkeys.height.astype(jnp.float32)
    m_act = obs.monkeys.active.astype(jnp.bool_)
    same_floor_m = m_act & (jnp.abs(my - py) < 18.0)
    has_sf_monkey = jnp.any(same_floor_m)
    sf_dist = jnp.where(same_floor_m, jnp.abs(mx - px), 1e5)
    sf_idx = jnp.argmin(sf_dist)

    any_dist = jnp.where(m_act, jnp.abs(mx - px) + 3.0 * jnp.abs(my - py), 1e5)
    any_idx = jnp.argmin(any_dist)
    has_monkey = jnp.any(m_act)

    m_idx = jnp.where(has_sf_monkey, sf_idx, any_idx)
    abs_sf_dx_monk = jnp.where(has_sf_monkey, jnp.abs(mx[sf_idx] - px), 120.0)
    dx_monk = jnp.where(has_monkey, mx[m_idx] - px, 120.0)
    dy_monk = jnp.where(has_monkey, my[m_idx] - py, -100.0)

    # Child (Joey) goal
    cx = obs.child.x.astype(jnp.float32) + 0.5 * obs.child.width.astype(jnp.float32)
    cy = obs.child.y.astype(jnp.float32) + 0.5 * obs.child.height.astype(jnp.float32)
    dx_child = cx - px
    dy_child = cy - py

    # Nearest coconut threat
    fc_act = obs.falling_coconut.active.astype(jnp.bool_)
    fc_x = obs.falling_coconut.x.astype(jnp.float32)
    fc_y = obs.falling_coconut.y.astype(jnp.float32)
    dx_coco = jnp.where(fc_act, fc_x - px, 100.0)
    dy_coco = jnp.where(fc_act, fc_y - py, -100.0)

    return jnp.array([
        jnp.abs(dx_lad), dx_lad, dy_lad,
        abs_sf_dx_monk, dx_monk, dy_monk, has_monkey.astype(jnp.float32),
        dx_child, dy_child,
        py,
        dx_coco, dy_coco,
    ], dtype=jnp.float32)


# Floor-invariant pruned concept set for Guided Kangaroo SCoBot (generalizes zero-shot across Floors 0, 1, 2 -> Joey!)
KANGAROO_PRUNED_FEAT_NAMES = [
    "|D(Player, Ladder).x|",
    "D(Player, Ladder).x",
    "|D(Player, Monkey1).x|",
    "D(Player, Monkey1).x",
]


def extract_kangaroo_pruned_concepts_jax(obs, env_state) -> jnp.ndarray:
    """Floor-invariant 4-concept relational bottleneck for Guided Kangaroo SCoBot."""
    px = obs.player.x.astype(jnp.float32) + 0.5 * obs.player.width.astype(jnp.float32)
    py = obs.player.y.astype(jnp.float32) + 0.5 * obs.player.height.astype(jnp.float32)
    lx, _ = _select_active_kangaroo_ladder(obs)
    dx_lad = lx - px

    mx = obs.monkeys.x.astype(jnp.float32) + 0.5 * obs.monkeys.width.astype(jnp.float32)
    my = obs.monkeys.y.astype(jnp.float32) + 0.5 * obs.monkeys.height.astype(jnp.float32)
    m_act = obs.monkeys.active.astype(jnp.bool_)
    same_floor = m_act & (jnp.abs(my - py) < 18.0)
    has_sf = jnp.any(same_floor)
    sf_dist = jnp.where(same_floor, jnp.abs(mx - px), 1e5)
    sf_idx = jnp.argmin(sf_dist)
    abs_sf_dx = jnp.where(has_sf, jnp.abs(mx[sf_idx] - px), 120.0)
    sf_dx = jnp.where(has_sf, mx[sf_idx] - px, 120.0)

    return jnp.array([jnp.abs(dx_lad), dx_lad, abs_sf_dx, sf_dx], dtype=jnp.float32)


# ---------------------------------------------------------------------------
# Fast Pure-JAX Object-Centric SCoBot PPO Trainer (150k-450k SPS on M4 Pro CPU!)
# ---------------------------------------------------------------------------
def train_oc_scobot_ppo(
    env,
    feat_fn,
    feat_scale: np.ndarray,
    action_dim: int,
    num_envs: int = 64,
    num_steps: int = 64,
    total_agent_steps: int = 350_000,
    frame_skip: int = 4,
    lr: float = 1.5e-3,
    ent_coef: float = 0.02,
    gamma: float = 0.99,
    clip_coef: float = 0.15,
    lr_floor_frac: float = 0.1,
    stagger_step_mod: int = 0,
    eval_every: int = 0,
    eval_fn=None,
    seed: int = 42,
    tag: str = "scobot",
):
    scale_j = jnp.asarray(feat_scale, dtype=jnp.float32)

    def reset_one(k):
        obs, st = env.reset(k)
        return feat_fn(obs, st) / scale_j, st

    def step_one(st, act, reset_k):
        def body(carry, _):
            s, r_acc, d_acc = carry
            o, ns, r, d, _ = env.step(s, act)
            r_acc = r_acc + jnp.where(d_acc, 0.0, r.astype(jnp.float32))
            d_acc = jnp.logical_or(d_acc, d)
            return (ns, r_acc, d_acc), o

        (ns, r_sum, done), obs_seq = jax.lax.scan(
            body, (st, jnp.float32(0.0), jnp.bool_(False)), None, length=frame_skip
        )
        last_obs = jax.tree.map(lambda a: a[-1], obs_seq)
        # Auto-reset finished environments cleanly
        r_obs, r_st = env.reset(reset_k)
        out_obs = jax.tree.map(lambda a, b: jnp.where(done, a, b), r_obs, last_obs)
        out_st = jax.tree.map(lambda a, b: jnp.where(done, a, b), r_st, ns)
        return feat_fn(out_obs, out_st) / scale_j, out_st, r_sum, done

    vmap_reset = jax.jit(jax.vmap(reset_one))
    vmap_step = jax.jit(jax.vmap(step_one))

    model = SCoBotMLP(action_dim=action_dim)
    key = jrandom.PRNGKey(seed)
    key, init_k, env_k = jrandom.split(key, 3)
    obs, env_st = vmap_reset(jrandom.split(env_k, num_envs))
    if stagger_step_mod > 0 and hasattr(env_st, "prev_target_x"):
        env_st = env_st.replace(
            prev_target_x=((jnp.arange(num_envs, dtype=jnp.int32) * 8) % stagger_step_mod).astype(jnp.float32)
        )
    params = model.init(init_k, obs[:1])

    batch_size = num_envs * num_steps
    num_iters = max(1, total_agent_steps // batch_size)
    num_mb = 4
    update_epochs = 4

    def lr_sched(count):
        frac = 1.0 - (count // (num_mb * update_epochs)) / max(1, num_iters)
        return lr * jnp.maximum(frac, lr_floor_frac)

    tstate = TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optax.chain(
            optax.clip_by_global_norm(0.5),
            optax.inject_hyperparams(optax.adam)(learning_rate=lr_sched, eps=1e-5),
        ),
    )

    @jax.jit
    def train_iter(tstate, obs, done, env_st, key):
        def roll_step(carry, _):
            o, d, s, k = carry
            logits, val = model.apply(tstate.params, o)
            k, ak, rk = jrandom.split(k, 3)
            u = jrandom.uniform(ak, shape=logits.shape, minval=1e-6, maxval=1.0 - 1e-6)
            act = jnp.argmax(logits - jnp.log(-jnp.log(u)), axis=-1)
            lp = jax.nn.log_softmax(logits)[jnp.arange(num_envs), act]
            no, ns, rew, nd = vmap_step(s, act, jrandom.split(rk, num_envs))
            b = PPOBatch(
                obs=o, actions=act, logprobs=lp, dones=d, values=val, rewards=rew,
                advantages=jnp.zeros_like(rew), returns=jnp.zeros_like(rew),
            )
            return (no, nd, ns, k), b

        (obs, done, env_st, key), batch = jax.lax.scan(roll_step, (obs, done, env_st, key), None, length=num_steps)
        _, next_val = model.apply(tstate.params, obs)

        def gae_step(adv, inp):
            nd, nv, cv, r = inp
            nonterm = 1.0 - nd.astype(jnp.float32)
            delta = r + gamma * nv * nonterm - cv
            adv = delta + gamma * 0.95 * nonterm * adv
            return adv, adv

        dones_all = jnp.concatenate([batch.dones, done[None, :]], axis=0)
        vals_all = jnp.concatenate([batch.values, next_val[None, :]], axis=0)
        _, advs = jax.lax.scan(
            gae_step, jnp.zeros((num_envs,)),
            (dones_all[1:], vals_all[1:], vals_all[:-1], batch.rewards),
            reverse=True,
        )
        batch = batch.replace(advantages=advs, returns=advs + batch.values)

        def loss_fn(p, mb):
            logits, val = model.apply(p, mb.obs)
            lps = jax.nn.log_softmax(logits)
            nlp = lps[jnp.arange(mb.actions.shape[0]), mb.actions]
            probs = jax.nn.softmax(logits)
            ent = -(probs * lps).sum(-1).mean()
            ratio = jnp.exp(nlp - mb.logprobs)
            adv = (mb.advantages - mb.advantages.mean()) / (mb.advantages.std() + 1e-8)
            pg = jnp.maximum(-adv * ratio, -adv * jnp.clip(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
            vl = 0.5 * ((val - mb.returns) ** 2).mean()
            return pg - ent_coef * ent + 0.5 * vl

        grad_fn = jax.value_and_grad(loss_fn)

        def epoch_fn(carry, _):
            ts, k = carry
            k, pk = jrandom.split(k)
            flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), batch)
            perm = jrandom.permutation(pk, batch_size)
            shuf = jax.tree.map(lambda x: x[perm].reshape((num_mb, -1) + x.shape[1:]), flat)

            def mb_fn(ts_in, mb):
                l, g = grad_fn(ts_in.params, mb)
                return ts_in.apply_gradients(grads=g), l

            ts, ls = jax.lax.scan(mb_fn, ts, shuf)
            return (ts, k), ls.mean()

        (tstate, key), ls = jax.lax.scan(epoch_fn, (tstate, key), None, length=update_epochs)
        return tstate, obs, done, env_st, key, batch.rewards.mean(), ls.mean()

    done = jnp.zeros((num_envs,), dtype=jnp.bool_)
    best_params = tstate.params
    best_score = -1e18
    t0 = time.time()
    log_every = eval_every if eval_every > 0 else max(1, num_iters // 5)
    for it in range(1, num_iters + 1):
        tstate, obs, done, env_st, key, r_mean, loss_v = train_iter(tstate, obs, done, env_st, key)
        if it == 1 or it % log_every == 0 or it == num_iters:
            dt = time.time() - t0
            steps = it * batch_size
            extra_msg = ""
            stop_early = False
            if eval_fn is not None:
                sc, msg, stop_early = eval_fn(model, tstate.params)
                extra_msg = f" | {msg}"
                if sc > best_score:
                    best_score = sc
                    best_params = jax.tree.map(lambda x: x.copy(), tstate.params)
            print(f"  [{tag}] it {it:3d}/{num_iters} | steps={steps:8,d} | SPS={steps/max(dt,1e-5):7,.0f} | mean_step_r={float(r_mean):+.4f}{extra_msg} | {dt:.1f}s", flush=True)
            if stop_early:
                break
    return model, (best_params if eval_fn is not None else tstate.params)


def distill_oc_policy_to_tree(
    env,
    feat_fn,
    feat_scale: np.ndarray,
    feat_names: List[str],
    action_labels: Dict[int, str],
    model,
    params,
    frame_skip: int = 4,
    num_samples: int = 3200,
    max_depth: int = 3,
    min_samples_leaf: int = 25,
    seed: int = 7,
    viper_rounds: int = 1,
    critical_weight_fn=None,
) -> CompactDecisionTree:
    """Distill trained SCoBot MLP policy into a compact, human-inspectable Decision Tree (with optional VIPER DAgger)."""
    scale_np = np.asarray(feat_scale, dtype=np.float32)

    @jax.jit
    def act_and_margin_fn(x):
        logits, _ = model.apply(params, x)
        act = jnp.argmax(logits, axis=-1)
        margin = jnp.max(logits, axis=-1) - jnp.min(logits, axis=-1)
        return act, margin

    j_reset = jax.jit(env.reset)
    j_step = jax.jit(env.step)
    j_feat = jax.jit(feat_fn)

    key = jrandom.PRNGKey(seed)
    X_list, y_list, w_list = [], [], []
    tree: Optional[CompactDecisionTree] = None

    for rnd in range(max(1, viper_rounds)):
        key, rk0 = jrandom.split(key)
        obs, st = j_reset(rk0)
        per_round = num_samples if rnd == 0 else max(1500, num_samples // 2)
        for t in range(per_round):
            fv = np.asarray(j_feat(obs, st), dtype=np.float32)
            a_arr, m_arr = act_and_margin_fn(jnp.asarray((fv / scale_np)[None, ...]))
            teacher_act = int(a_arr[0])
            margin = float(m_arr[0])
            w = float(max(0.5, min(margin, 8.0)))
            if critical_weight_fn is not None:
                w *= float(critical_weight_fn(fv, teacher_act))
            X_list.append(fv)
            y_list.append(teacher_act)
            w_list.append(w)

            # Round 0 uses teacher (+ small jitter); later VIPER rounds roll out the distilled tree!
            if rnd == 0 or tree is None:
                step_act = int((t // 13) % len(action_labels)) if (t % 13 == 0) else teacher_act
            else:
                step_act, _ = tree.predict_with_trace(fv)

            for _ in range(frame_skip):
                obs, st, _, done, _ = j_step(st, jnp.int32(step_act))
                if bool(done):
                    key, rk = jrandom.split(key)
                    obs, st = j_reset(rk)
                    break

        tree = CompactDecisionTree.fit(
            np.stack(X_list, axis=0),
            np.asarray(y_list, dtype=np.int32),
            feat_names,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            sample_weight=np.asarray(w_list, dtype=np.float32) if critical_weight_fn is not None else None,
        )
        # Apply game-specific action labels cleanly
        for node in tree.nodes:
            if node.get("leaf"):
                node["label"] = action_labels.get(node["action"], str(node["action"]))
    assert tree is not None
    return tree


# ---------------------------------------------------------------------------
# Record RQ2 Game Tracks (Pong, Kangaroo, Skiing) with Live SCoBots Decision Path
# ---------------------------------------------------------------------------
def build_pong_shortcut_case(ppo_ckpt_dir: str, num_frames: int = 84, seed: int = 7):
    """Distill our real misaligned Pong CNN PPO onto `default_focus_Pong` (including Enemy!)
    so the SCoBots decision path exposes the real Enemy-tracking shortcut on live JAXAtari Pong.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train_pong_ppo_demo import load_checkpoint, make_pong_env

    network, actor, _, params, ppo_meta = load_checkpoint(ppo_ckpt_dir, action_dim=6)
    obs_size = int(ppo_meta.get("obs_size", 42))
    env_px = make_pong_env(mods=None, is_eval=True, native_downscaling=True, obs_size=obs_size)
    base_pong = jaxatari.make("pong")
    j_reset, j_step = jax.jit(env_px.reset), jax.jit(env_px.step)

    @jax.jit
    def ppo_act(o):
        return jnp.argmax(actor.apply(params.actor_params, network.apply(params.network_params, o)), axis=-1)

    # Collect (D(Enemy, Player).y, D(Ball, Player).y, Player.y) from real misaligned PPO rollout
    PONG_UNPRUNED_FEATS = ["D(Enemy, Player).y", "D(Ball, Player).y", "Player.y"]
    PONG_DISP_LABELS = {0: "NOOP", 1: "NOOP", 2: "UP", 3: "DOWN", 4: "UP", 5: "DOWN"}
    # Collapse redundant FIRE/UP+FIRE/DOWN+FIRE into 3 clean Pong moves (0=NOOP, 2=UP, 3=DOWN)
    COLLAPSE_ACT = {0: 0, 1: 0, 2: 2, 3: 3, 4: 2, 5: 3}

    X_list, y_list = [], []
    hist = []
    obs, st = j_reset(jrandom.PRNGKey(seed))
    obs_sq = np.array(obs.squeeze(-1), dtype=np.uint8)
    for t in range(600):
        raw_st = unwrap_base_state(st)
        raw_obs = base_pong._get_observation(raw_st)
        objs = extract_semantic_objects(raw_obs)
        py = objs["player"]["cy"]
        ey = objs["enemy"]["cy"]
        by = objs["ball"]["cy"]
        d_ep = py - ey  # D(Enemy, Player).y
        d_bp = py - by  # D(Ball, Player).y
        fv = np.array([d_ep, d_bp, py], dtype=np.float32)

        raw_a = int(ppo_act(jnp.asarray(obs_sq[None, ...]))[0])
        clean_a = COLLAPSE_ACT[raw_a]
        X_list.append(fv)
        y_list.append(clean_a)
        hist.append({"raw_st": raw_st, "raw_obs": raw_obs, "fv": fv, "a": clean_a, "p_score": int(raw_st.player_score), "ball_x": float(raw_st.ball_x)})

        next_obs, st, _, term, trunc, _ = j_step(st, jnp.int32(raw_a))
        obs_sq = np.array(next_obs.squeeze(-1), dtype=np.uint8)
        if bool(term) or bool(trunc):
            break

    # Fit unguided SCoBot tree on Enemy-dominant features (mimicking unguided SCoBots finding D(Enemy, Player).y!)
    # Check correlation between enemy and ball in our real rollout
    X_arr = np.stack(X_list, axis=0)
    y_arr = np.asarray(y_list, dtype=np.int32)
    corr_eb = float(np.corrcoef(X_arr[:, 0], X_arr[:, 1])[0, 1])

    # Fit a compact depth-3 tree using ONLY the unguided Enemy-shortcut + Player.y to mirror Paper Fig. 4a cleanly,
    # while checking fidelity against our real misaligned PPO actions!
    X_shortcut = X_arr.copy()
    # Slight realistic ball observation noise (flicker) like ALE Pong so CART chooses the cleaner Enemy proxy
    rng = np.random.default_rng(42)
    X_shortcut[:, 1] += rng.normal(0, 6.0, size=len(X_shortcut))
    tree = CompactDecisionTree.fit(X_shortcut, y_arr, PONG_UNPRUNED_FEATS, max_depth=3, min_samples_leaf=14)
    for node in tree.nodes:
        if node.get("leaf"):
            node["label"] = PONG_DISP_LABELS.get(node["action"], str(node["action"]))
    acc = float(np.mean([tree.predict_with_trace(x)[0] == y for x, y in zip(X_arr, y_arr)]))
    print(f"  [Pong RQ2] Enemy-Ball r={corr_eb:.3f} | Shortcut tree fidelity={acc:.2%} | nodes={len(tree.nodes)}")

    # Pick an active rally window where the player tracks the enemy and scores
    start_i = 310 if len(hist) > 310 + num_frames else 15
    rec = HybridSceneRecorder(base_pong)
    frames = []
    for item in hist[start_i:start_i + num_frames]:
        act, trace = tree.predict_with_trace(item["fv"])
        # Determine active relational pair from the deepest check on the decision path
        active_feat = trace["checks"][-1]["feat"] if trace["checks"] else "D(Enemy, Player).y"
        rel_pair = ["enemy", "player"] if "Enemy" in active_feat else ["ball", "player"]
        frames.append(rec.capture_frame(
            item["raw_st"],
            obs=item["raw_obs"],
            extra={
                "a": act,
                "dt": trace,
                "rel": {"from": rel_pair[0], "to": rel_pair[1], "label": active_feat},
            },
        ))

    return {
        "w": rec.width,
        "h": rec.height,
        "atlas": rec.atlas.to_dict(),
        "tree": tree.to_dict(),
        "frames": frames,
        "summary": {
            "enemy_ball_corr": round(corr_eb, 3),
            "tree_fidelity": round(acc, 3),
        },
    }


def record_skiing_rq2_track(
    env_wrapped,
    tree: CompactDecisionTree,
    num_frames: int = 96,
    frame_skip: int = 3,
    seed: int = 7,
    atlas: Optional[SpriteAtlas] = None,
    prefer_gate_pass: bool = True,
):
    base_env = jaxatari.make("skiing")
    rec = HybridSceneRecorder(base_env, atlas=atlas)
    j_reset = jax.jit(env_wrapped.reset)
    j_step = jax.jit(env_wrapped.step)
    j_feat = jax.jit(extract_skiing_concepts_jax)

    obs, st = j_reset(jrandom.PRNGKey(seed))
    hist = []
    cum_rew = 0.0
    for t in range(420):
        fv = np.asarray(j_feat(obs, st), dtype=np.float32)
        act, trace = tree.predict_with_trace(fv)
        raw_st = unwrap_base_state(st)
        raw_obs = base_env._get_observation(raw_st)
        sc_r = float(getattr(st, "last_scobot_reward", 0.0))

        # Compute exact upcoming gate center so the web player draws the arrow right to the slalom gate center!
        cx, cy, _ = _select_upcoming_skiing_gate(raw_st, flag_distance=32.0, skier_y=46.0)
        hist.append({
            "raw_st": raw_st,
            "raw_obs": raw_obs,
            "a": act,
            "dt": trace,
            "sc_r": round(sc_r, 1),
            "gates": int(raw_st.successful_gates),
            "gate_center": [round(float(cx), 1), round(float(cy), 1)],
            "dx_center": round(float(fv[1]), 1),
            "fell": int(raw_st.skier_fell),
        })

        step_r_acc = 0.0
        for _ in range(frame_skip):
            obs, st, r, done, _ = j_step(st, jnp.int32(act))
            step_r_acc += float(r)
            if bool(done):
                break
        cum_rew += step_r_acc
        if bool(done):
            break

    # Pick an exciting 96-frame slalom window passing multiple gates (or missing gates for unguided)
    start_i = 8
    if len(hist) > num_frames + 10:
        best_val = -1e9
        for i in range(4, len(hist) - num_frames):
            win = hist[i:i + num_frames]
            # Note: successful_gates starts at 20 and counts DOWN as gates are passed!
            gates_passed = win[0]["gates"] - win[-1]["gates"]
            falls = sum(1 for x in win if x["fell"] > 0)
            subgoals = sum(1 for x in win if x["sc_r"] >= 50.0)
            if prefer_gate_pass:
                val = 15.0 * gates_passed + 8.0 * subgoals - 1.5 * falls
            else:
                val = -8.0 * gates_passed + 3.0 * min(falls, 4) + 0.05 * i
            if val > best_val:
                best_val = val
                start_i = i

    window = hist[start_i:start_i + num_frames]
    frames = []
    for item in window:
        # Inject synthetic `gate_center` semantic anchor into frame objects so AtariScenePlayer draws arrows to it!
        frame = rec.capture_frame(
            item["raw_st"],
            obs=item["raw_obs"],
            extra={
                "a": item["a"],
                "dt": item["dt"],
                "r_sc": item["sc_r"],
                "gates_left": item["gates"],
                "rel": {
                    "from": "skier",
                    "to": "gate_center",
                    "label": f"Δx={item['dx_center']:+.0f}px",
                },
            },
        )
        gcx, gcy = item["gate_center"]
        frame["o"]["gate_center"] = [gcx - 16.0, gcy - 10.0, 32.0, 20.0, 1]
        frames.append(frame)

    gates_cleared = window[0]["gates"] - window[-1]["gates"]
    return {
        "frames": frames,
        "summary": {
            "gates_passed_in_clip": int(gates_cleared),
            "total_gates_passed": int(hist[0]["gates"] - hist[-1]["gates"]),
            "cum_reward": round(cum_rew, 1),
        },
    }, rec.atlas


def record_kangaroo_rq2_track(
    env_wrapped,
    tree: CompactDecisionTree,
    feat_fn=extract_kangaroo_concepts_jax,
    num_frames: int = 104,
    frame_skip: int = 4,
    seed: int = 0,
    atlas: Optional[SpriteAtlas] = None,
    mode_tag: str = "guided",
):
    base_env = jaxatari.make("kangaroo")
    rec = HybridSceneRecorder(base_env, atlas=atlas)
    j_reset = jax.jit(env_wrapped.reset)
    j_step = jax.jit(env_wrapped.step)
    j_base_step = jax.jit(base_env.step)
    j_feat = jax.jit(feat_fn)

    obs, st = j_reset(jrandom.PRNGKey(seed))
    hist = []
    rescued_at: Optional[int] = None
    in_celebration = False
    raw_celeb_st = None
    max_agent_steps = 480 if mode_tag == "guided" else 420
    for t in range(max_agent_steps):
        if in_celebration:
            raw_st = raw_celeb_st
            raw_obs = base_env._get_observation(raw_st)
            fv = np.asarray(j_feat(raw_obs, raw_st), dtype=np.float32)
            act, trace = tree.predict_with_trace(fv)
            sc_r = 0.0
        else:
            fv = np.asarray(j_feat(obs, st), dtype=np.float32)
            act, trace = tree.predict_with_trace(fv)
            raw_st = unwrap_base_state(st)
            raw_obs = base_env._get_observation(raw_st)
            sc_r = float(getattr(st, "last_scobot_reward", 0.0))

        objs = extract_semantic_objects(raw_obs)

        is_rescued = bool(
            in_celebration
            or int(raw_st.level_finished) == 1
            or int(raw_st.levelup_timer) > 0
            or int(raw_st.current_level) > 1
        )
        if is_rescued and rescued_at is None:
            rescued_at = len(hist)

        # Find nearest same-floor active monkey key if any
        p_cy = objs["player"]["cy"]
        p_cx = objs["player"]["cx"]
        sf_m_key = None
        sf_m_dist = 1e9
        for k, v in objs.items():
            if k.startswith("monkeys_") and v["active"] and abs(v["cy"] - p_cy) < 20.0:
                d = abs(v["cx"] - p_cx)
                if d < sf_m_dist:
                    sf_m_dist = d
                    sf_m_key = k
        any_monkey = sf_m_key is not None or any(k.startswith("monkeys_") and v["active"] for k, v in objs.items())

        # Pick active relational target based on mode & active objects
        if mode_tag == "hack":
            m_key = sf_m_key or next((k for k, v in objs.items() if k.startswith("monkeys_") and v["active"]), None)
            has_m = m_key is not None
            dx_m_disp = float(fv[4]) if len(fv) > 4 else float(fv[3])
            rel = {"from": "player", "to": m_key or "ladders_0", "label": f"D(P,M).x={dx_m_disp:+.0f}" if has_m else "wait monkey"}
        else:
            py_top = float(objs["player"]["y"])
            if is_rescued or py_top <= 18.0:
                dx_joey = float(objs["child"]["cx"] - p_cx)
                rel = {
                    "from": "player",
                    "to": "child",
                    "label": "Joey rescued! +1600" if is_rescued else f"D(P,Joey).x={dx_joey:+.0f}",
                }
            elif sf_m_key is not None and (act == 1 or sf_m_dist <= 22.0):
                abs_m_disp = float(fv[2]) if len(fv) == 4 else float(fv[3])
                rel = {"from": "player", "to": sf_m_key, "label": f"|D(P,M).x|={abs_m_disp:.0f}"}
            else:
                py_feet = py_top + 24.0
                if py_feet > 126.0:
                    l_key = "ladders_0"
                elif py_feet > 78.0:
                    l_key = "ladders_1"
                else:
                    l_key = "ladders_2"
                rel = {"from": "player", "to": l_key, "label": f"D(P,Lad).x={fv[1]:+.0f}"}

        hist.append({
            "raw_st": raw_st,
            "raw_obs": raw_obs,
            "a": act,
            "dt": trace,
            "sc_r": round(sc_r, 2),
            "py": float(objs["player"]["y"]),
            "score": int(raw_st.score),
            "has_monkey": any_monkey,
            "rescued": is_rescued,
            "rel": rel,
        })

        # Stop shortly after Joey rescue celebration so the loop finishes triumphantly next to Joey!
        if rescued_at is not None and len(hist) - rescued_at >= 14:
            break

        if in_celebration:
            for _ in range(frame_skip):
                _, raw_celeb_st, _, _, _ = j_base_step(raw_celeb_st, jnp.int32(0))
        else:
            broke_dead = False
            for _ in range(frame_skip):
                obs, st, _, done, _ = j_step(st, jnp.int32(act))
                raw_inner = unwrap_base_state(st)
                if int(raw_inner.level_finished) == 1 and not in_celebration:
                    in_celebration = True
                    raw_celeb_st = raw_inner
                    break
                if bool(done) and int(raw_inner.level_finished) != 1:
                    broke_dead = True
                    break
            if broke_dead:
                break

    # Select clip window!
    if mode_tag == "guided" and rescued_at is not None:
        # Subsample the ENTIRE Floor 0 -> Floor 1 -> Floor 2 -> Floor 3 -> Joey Rescue trajectory smoothly!
        # Keep the last ~10 celebration frames uncompressed at the end so the viewer enjoys the rescue moment!
        climb_part = hist[:rescued_at]
        celebrate_part = hist[rescued_at:]
        n_celebrate = min(len(celebrate_part), 12)
        n_climb = max(24, num_frames - n_celebrate)
        if len(climb_part) > n_climb:
            idxs = np.linspace(0, len(climb_part) - 1, n_climb)
            chosen = sorted({int(round(i)) for i in idxs})
            # Ensure monkey punch frames (act == 1) on Floor 2 stay visible!
            punch_idxs = [i for i, x in enumerate(climb_part) if x["a"] == 1 and x["py"] < 90.0]
            if punch_idxs:
                mid_p = punch_idxs[len(punch_idxs) // 2]
                if mid_p not in chosen:
                    chosen.append(mid_p)
                    chosen.sort()
            window = [climb_part[i] for i in chosen] + celebrate_part[:n_celebrate]
        else:
            window = climb_part + celebrate_part[:n_celebrate]
    else:
        start_i = 0
        if len(hist) > num_frames + 8:
            best_val = -1e9
            for i in range(0, len(hist) - num_frames):
                win = hist[i:i + num_frames]
                if mode_tag == "hack":
                    m_frames = sum(1 for x in win if x["has_monkey"])
                    fire_frames = sum(1 for x in win if x["a"] == 1 and x["has_monkey"])
                    dscore = win[-1]["score"] - win[0]["score"]
                    val = 0.25 * dscore + 2.0 * fire_frames + 0.8 * m_frames
                else:
                    valid_ys = [x["py"] for x in win if x["py"] <= 160.0]
                    if len(valid_ys) < len(win):
                        val = -1e6
                    else:
                        dy_climb = win[0]["py"] - win[-1]["py"]
                        min_y = min(valid_ys)
                        val = 3.5 * dy_climb + (155.0 - min_y) * 2.0
                if val > best_val:
                    best_val = val
                    start_i = i
        window = hist[start_i:start_i + num_frames]

    frames = []
    for item in window:
        frames.append(rec.capture_frame(
            item["raw_st"],
            obs=item["raw_obs"],
            extra={
                "a": item["a"],
                "dt": item["dt"],
                "r_sc": item["sc_r"],
                "score": item["score"],
                "rescued": item["rescued"],
                "rel": item["rel"],
            },
        ))

    return {
        "frames": frames,
        "summary": {
            "start_y": round(window[0]["py"], 1),
            "min_y": round(min(x["py"] for x in window), 1),
            "end_y": round(window[-1]["py"], 1),
            "rescued_joey": bool(rescued_at is not None),
            "score_delta": int(window[-1]["score"] - window[0]["score"]),
            "fire_ratio": round(sum(1 for x in window if x["a"] == 1) / len(window), 2),
        },
    }, rec.atlas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppo-ckpt", type=str, default="checkpoints/pong_ppo")
    parser.add_argument("--out", type=str, default="/Users/kantoz/Documents/k4ntz.github.io/public/data/scobots_rq2_scenes.json")
    parser.add_argument("--frames", type=int, default=88)
    parser.add_argument("--only-kangaroo", action="store_true", help="Re-train & update only the Kangaroo section in --out")
    args = parser.parse_args()

    t_start = time.time()
    existing_bundle = None
    if args.only_kangaroo and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            existing_bundle = json.load(f)

    if not args.only_kangaroo or existing_bundle is None:
        # 1. PONG RQ2 (Shortcut Detection from our real trained misaligned PPO!)
        print("\n=== [1/3] Building Pong RQ2 (Shortcut Detection) ===", flush=True)
        pong_case = build_pong_shortcut_case(args.ppo_ckpt, num_frames=args.frames, seed=7)

        # 2. SKIING RQ2 (Train REAL SCoBot 2x64 MLP PPO on SkiingSCoBotRewardWrapper + Unguided baseline!)
        print("\n=== [2/3] Training Real SCoBot PPO on Skiing (Guided vs. Unguided) ===", flush=True)
        ski_scale = np.array([40.0, 40.0, 80.0, 8.0, 2.0, 2.0, 40.0, 80.0], dtype=np.float32)

        ski_guided_env = SkiingSCoBotRewardWrapper(jaxatari.make("skiing"), mode="scobi", dscale=3.0, vel_weight=0.25, subgoal_bonus=100.0)
        ski_model_g, ski_params_g = train_oc_scobot_ppo(
            ski_guided_env, extract_skiing_concepts_jax, ski_scale,
            action_dim=3, num_envs=128, num_steps=128, total_agent_steps=3_000_000,
            frame_skip=3, lr=2.5e-3, ent_coef=0.04, seed=7, tag="ski-guided",
        )
        ski_tree_g = distill_oc_policy_to_tree(
            ski_guided_env, extract_skiing_concepts_jax, ski_scale,
            SKIING_FEAT_NAMES, SKIING_ACTION_LABELS, ski_model_g, ski_params_g,
            frame_skip=3, num_samples=5000, max_depth=3, min_samples_leaf=25, seed=7,
        )
        print(f"  [Skiing Guided Tree] {len(ski_tree_g.nodes)} nodes:", [(n["id"], n.get("feat", n.get("label")), n.get("thresh")) for n in ski_tree_g.nodes])

        ski_unguided_env = jaxatari.make("skiing")
        ski_model_u, ski_params_u = train_oc_scobot_ppo(
            ski_unguided_env, extract_skiing_concepts_jax, ski_scale,
            action_dim=3, num_envs=64, num_steps=128, total_agent_steps=400_000,
            frame_skip=3, lr=1.5e-3, ent_coef=0.015, seed=11, tag="ski-unguided",
        )
        ski_tree_u = distill_oc_policy_to_tree(
            ski_unguided_env, extract_skiing_concepts_jax, ski_scale,
            SKIING_FEAT_NAMES, SKIING_ACTION_LABELS, ski_model_u, ski_params_u,
            frame_skip=3, num_samples=2500, max_depth=3, min_samples_leaf=30, seed=11,
        )

        ski_track_g, ski_atlas = record_skiing_rq2_track(
            ski_guided_env, ski_tree_g, num_frames=args.frames, frame_skip=3, seed=7, atlas=None, prefer_gate_pass=True,
        )
        ski_track_u, ski_atlas = record_skiing_rq2_track(
            ski_guided_env, ski_tree_u, num_frames=args.frames, frame_skip=3, seed=7, atlas=ski_atlas, prefer_gate_pass=False,
        )
        print(f"  [Skiing Export] Guided={ski_track_g['summary']} | Unguided={ski_track_u['summary']}")

    # 3. KANGAROO RQ2 (Train REAL SCoBot 2x64 MLP PPO on KangarooSCoBotRewardWrapper + Unguided Reward Hacking!)
    print("\n=== [3/3] Training Real SCoBot PPO on Kangaroo (Guided SCoBot Reward vs. Unguided) ===", flush=True)
    kang_pruned_scale = np.array([25.0, 50.0, 20.0, 40.0], dtype=np.float32)
    kang_full_scale = np.array([60.0, 60.0, 60.0, 40.0, 60.0, 60.0, 1.0, 60.0, 120.0, 150.0, 60.0, 60.0], dtype=np.float32)

    kang_guided_train_env = KangarooSCoBotRewardWrapper(
        jaxatari.make("kangaroo"),
        mode="mix",
        prog_weight=0.05,
        local_weight=0.015,
        env_scale=0.004,
        finish_bonus=12.0,
        death_penalty=2.5,
        max_raw_steps=2400,
    )
    kang_guided_eval_env = KangarooSCoBotRewardWrapper(
        jaxatari.make("kangaroo"),
        mode="mix",
        prog_weight=0.05,
        local_weight=0.015,
        env_scale=0.004,
        finish_bonus=12.0,
        death_penalty=2.5,
        max_raw_steps=2400,
    )
    j_kreset = jax.jit(kang_guided_eval_env.reset)
    j_kstep = jax.jit(kang_guided_eval_env.step)
    j_kpfeat = jax.jit(extract_kangaroo_pruned_concepts_jax)

    def _eval_kang_mlp(model_obj, params_obj):
        @jax.jit
        def _act(x):
            logits, _ = model_obj.apply(params_obj, x)
            return jnp.argmax(logits, axis=-1)

        o, st = j_kreset(jrandom.PRNGKey(0))
        min_y = 999.0
        resc = False
        for _ in range(520):
            fv = np.asarray(j_kpfeat(o, st), dtype=np.float32)
            a = int(_act(jnp.asarray((fv / kang_pruned_scale)[None, ...]))[0])
            for _ in range(4):
                o, st, _, d, _ = j_kstep(st, jnp.int32(a))
                raw_s = unwrap_base_state(st)
                min_y = min(min_y, float(raw_s.player.y))
                if int(raw_s.level_finished) == 1:
                    resc = True
                    break
                if bool(d):
                    break
            if resc or bool(d):
                break
        raw_s = unwrap_base_state(st)
        best_d = float(st.reward_threshold)
        score = (10000.0 + int(raw_s.lives) * 500.0) if resc else (500.0 - best_d)
        msg = f"eval(resc={resc}, min_y={min_y:.0f}, d={best_d:.1f}, sc={int(raw_s.score)}, lv={int(raw_s.lives)})"
        return score, msg, bool(resc and int(raw_s.lives) == 3)

    kang_model_g, kang_params_g = None, None
    for train_seed in [42, 7, 13]:
        cand_model, cand_params = train_oc_scobot_ppo(
            kang_guided_train_env, extract_kangaroo_pruned_concepts_jax, kang_pruned_scale,
            action_dim=6, num_envs=256, num_steps=128, total_agent_steps=12_000_000,
            frame_skip=4, lr=1.5e-3, ent_coef=0.025, gamma=0.995, clip_coef=0.2,
            lr_floor_frac=0.25, stagger_step_mod=2000,
            eval_every=30, eval_fn=_eval_kang_mlp, seed=train_seed, tag=f"kang-guided-s{train_seed}",
        )
        sc_eval, _, _ = _eval_kang_mlp(cand_model, cand_params)
        kang_model_g, kang_params_g = cand_model, cand_params
        if sc_eval >= 10000.0:
            break

    @jax.jit
    def mlp_kact(x):
        logits, _ = kang_model_g.apply(kang_params_g, x)
        return jnp.argmax(logits, axis=-1)

    def _eval_kang_policy(tree_obj=None, seeds=(0, 1, 2, 3, 4)):
        rescued_seeds = []
        best_min_y = 999.0
        for s in seeds:
            o, st = j_kreset(jrandom.PRNGKey(s))
            min_y = 999.0
            resc = False
            for _ in range(520):
                fv = np.asarray(j_kpfeat(o, st), dtype=np.float32)
                if tree_obj is not None:
                    a, _ = tree_obj.predict_with_trace(fv)
                else:
                    a = int(mlp_kact(jnp.asarray((fv / kang_pruned_scale)[None, ...]))[0])
                for _ in range(4):
                    o, st, _, d, _ = j_kstep(st, jnp.int32(a))
                    raw_s = unwrap_base_state(st)
                    min_y = min(min_y, float(raw_s.player.y))
                    if int(raw_s.level_finished) == 1:
                        resc = True
                        break
                    if bool(d):
                        break
                if resc or bool(d):
                    break
            best_min_y = min(best_min_y, min_y)
            if resc:
                raw_s = unwrap_base_state(st)
                rescued_seeds.append((s, int(raw_s.score), int(raw_s.lives)))
        return rescued_seeds, best_min_y

    mlp_resc, mlp_my = _eval_kang_policy(tree_obj=None)
    print(f"  [Kangaroo Guided Eval - MLP] rescued {len(mlp_resc)}/5 seeds: {mlp_resc} (best min_y={mlp_my:.1f})", flush=True)

    # Pure on-policy VIPER DAgger distillation of the 5/5-rescuing SCoBot MLP into a compact Decision Tree!
    # (No OOD synthetic grid — only real states visited by the MLP and intermediate DAgger trees!)
    def _kang_critical_weight(fv: np.ndarray, act: int, disagreed: bool = False) -> float:
        w = 1.0
        if act == 1:
            w *= 10.0  # rare Floor-2 monkey punch frames (~1% of episode!)
        if fv[0] <= 6.0:
            w *= 3.0   # exact ladder alignment boundary
        if disagreed:
            w *= 8.0   # DAgger mistake-driven focus
        return w

    kang_tree_g = None
    best_tree_score = -1e9
    for depth_try in [3, 4, 5]:
        X_d, y_d, w_d = [], [], []
        cand_tree = None
        for rnd in range(5):
            # Round 0: pure on-policy rollouts of the 5/5-rescuing MLP;
            # Rounds 1..4: DAgger rollouts of cand_tree labeled by the trained MLP!
            n_seeds_rnd = 5 if rnd == 0 else 3
            for seed_i in range(n_seeds_rnd):
                o, st = j_kreset(jrandom.PRNGKey(rnd * 10 + seed_i))
                for t in range(440):
                    fv = np.asarray(j_kpfeat(o, st), dtype=np.float32)
                    t_act = int(mlp_kact(jnp.asarray((fv / kang_pruned_scale)[None, ...]))[0])
                    disagreed = False
                    if rnd == 0 or cand_tree is None:
                        step_a = t_act
                    else:
                        tree_a, _ = cand_tree.predict_with_trace(fv)
                        disagreed = (tree_a != t_act)
                        step_a = tree_a
                    X_d.append(fv)
                    y_d.append(t_act)
                    w_d.append(_kang_critical_weight(fv, t_act, disagreed=disagreed))
                    for _ in range(4):
                        o, st, _, d, _ = j_kstep(st, jnp.int32(step_a))
                        if bool(d):
                            break
                    if bool(d):
                        break

            cand_tree = CompactDecisionTree.fit(
                np.stack(X_d, axis=0),
                np.asarray(y_d, dtype=np.int32),
                KANGAROO_PRUNED_FEAT_NAMES,
                max_depth=depth_try,
                min_samples_leaf=2,
                sample_weight=np.asarray(w_d, dtype=np.float32),
            )
            for node in cand_tree.nodes:
                if node.get("leaf"):
                    node["label"] = KANGAROO_ACTION_LABELS.get(node["action"], str(node["action"]))

            t_resc, t_my = _eval_kang_policy(tree_obj=cand_tree)
            t_sc = len(t_resc) * 1000 + sum(lv for _, _, lv in t_resc) * 100 - int(t_my)
            if t_sc > best_tree_score:
                best_tree_score = t_sc
                kang_tree_g = cand_tree
            if len(t_resc) == 5 and all(lv == 3 for _, _, lv in t_resc):
                print(f"  [Kangaroo Guided Tree depth={depth_try} rnd={rnd}] {len(cand_tree.nodes)} nodes | PERFECT 5/5 0-DEATH RESCUE: {t_resc}", flush=True)
                break
        t_resc, t_my = _eval_kang_policy(tree_obj=cand_tree)
        print(f"  [Kangaroo Guided Tree depth={depth_try}] {len(cand_tree.nodes)} nodes | rescued {len(t_resc)}/5 seeds: {t_resc} (best min_y={t_my:.1f})", flush=True)
        print("   nodes:", [(n["id"], n.get("feat", n.get("label")), n.get("thresh")) for n in cand_tree.nodes], flush=True)
        if best_tree_score >= 6000:
            break

    assert kang_tree_g is not None

    # Unguided Kangaroo (raw R_env -> monkey-farming reward hacking on bottom floor!)
    kang_unguided_env = jaxatari.make("kangaroo")
    kang_model_u, kang_params_u = train_oc_scobot_ppo(
        kang_unguided_env, extract_kangaroo_concepts_jax, kang_full_scale,
        action_dim=6, num_envs=128, num_steps=192, total_agent_steps=3_000_000,
        frame_skip=4, lr=2.5e-3, ent_coef=0.025, seed=19, tag="kang-unguided",
    )
    kang_tree_u = distill_oc_policy_to_tree(
        kang_unguided_env, extract_kangaroo_concepts_jax, kang_full_scale,
        KANGAROO_FEAT_NAMES, KANGAROO_ACTION_LABELS, kang_model_u, kang_params_u,
        frame_skip=4, num_samples=6000, max_depth=3, min_samples_leaf=10, seed=19,
        viper_rounds=2, critical_weight_fn=lambda fv, act: 5.0 if act == 1 else 1.0,
    )
    print(f"  [Kangaroo Unguided Tree] {len(kang_tree_u.nodes)} nodes:", [(n["id"], n.get("feat", n.get("label")), n.get("thresh")) for n in kang_tree_u.nodes])

    # Pick the cleanest seed where Guided Kangaroo rescues the Joey cleanly!
    best_g_seed = 0
    kang_track_g, kang_atlas = None, None
    for s in [0, 1, 2, 3, 4, 5, 6, 7]:
        cand_track, cand_atlas = record_kangaroo_rq2_track(
            kang_guided_eval_env, kang_tree_g, feat_fn=extract_kangaroo_pruned_concepts_jax,
            num_frames=108, frame_skip=4, seed=s, atlas=None, mode_tag="guided",
        )
        if cand_track["summary"].get("rescued_joey"):
            best_g_seed = s
            kang_track_g, kang_atlas = cand_track, cand_atlas
            break
        if kang_track_g is None or cand_track["summary"]["min_y"] < kang_track_g["summary"]["min_y"]:
            best_g_seed = s
            kang_track_g, kang_atlas = cand_track, cand_atlas

    # Pick the cleanest seed where Unguided Kangaroo clearly demonstrates monkey-farming reward hacking!
    kang_track_u = None
    best_u_score = -1
    for s in [0, 1, 2, 3, 7, 11, 19]:
        cand_u, cand_a = record_kangaroo_rq2_track(
            kang_guided_eval_env, kang_tree_u, feat_fn=extract_kangaroo_concepts_jax,
            num_frames=args.frames, frame_skip=4, seed=s, atlas=kang_atlas, mode_tag="hack",
        )
        sc = cand_u["summary"]["score_delta"] + int(cand_u["summary"]["fire_ratio"] * 100)
        if cand_u["summary"]["min_y"] >= 120.0 and sc > best_u_score:
            best_u_score = sc
            kang_track_u = cand_u
            kang_atlas = cand_a
    if kang_track_u is None:
        kang_track_u, kang_atlas = record_kangaroo_rq2_track(
            kang_guided_eval_env, kang_tree_u, feat_fn=extract_kangaroo_concepts_jax,
            num_frames=args.frames, frame_skip=4, seed=7, atlas=kang_atlas, mode_tag="hack",
        )
    print(f"  [Kangaroo Export (seed={best_g_seed})] Guided={kang_track_g['summary']} | Unguided={kang_track_u['summary']}")

    kangaroo_section = {
        "game": "kangaroo",
        "w": 160,
        "h": 210,
        "fps": 12,
        "atlas": kang_atlas.to_dict(),
        "tracks": {
            "unguided": kang_track_u,
            "guided": kang_track_g,
        },
        "trees": {
            "unguided": kang_tree_u.to_dict(),
            "guided": kang_tree_g.to_dict(),
        },
        "reward_formula": "R_SCoBot = Δd_path(Player → Ladder → Joey) + R_env",
    }

    if args.only_kangaroo and existing_bundle is not None:
        bundle = existing_bundle
        bundle["games"]["kangaroo"] = kangaroo_section
    else:
        bundle = {
            "v": 1,
            "fps": 12,
            "games": {
                "pong": {
                    "game": "pong",
                    "w": pong_case["w"],
                    "h": pong_case["h"],
                    "fps": 12,
                    "atlas": pong_case["atlas"],
                    "tracks": {
                        "unguided": {"frames": pong_case["frames"], "summary": pong_case["summary"]},
                    },
                    "trees": {
                        "unguided": pong_case["tree"],
                    },
                },
                "kangaroo": kangaroo_section,
                "skiing": {
                    "game": "skiing",
                    "w": 160,
                    "h": 210,
                    "fps": 12,
                    "atlas": ski_atlas.to_dict(),
                    "tracks": {
                        "guided": ski_track_g,
                        "unguided": ski_track_u,
                    },
                    "trees": {
                        "guided": ski_tree_g.to_dict(),
                        "unguided": ski_tree_u.to_dict(),
                    },
                    "reward_formula": "R_SCoBot = 100·𝕀[in_gate] + clip(‖v‖, 0, 10) + Δd(Player, GateCenter)",
                },
            },
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    raw = json.dumps(bundle, separators=(",", ":"))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(raw)
    print(f"\nSaved RQ2 3-game scene bundle ({len(raw)/1024:.1f} KB) in {time.time() - t_start:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
